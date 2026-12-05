import { and, eq, inArray, sql } from 'drizzle-orm';
import type { Db } from '../db/client';
import {
  agents,
  benchmarkRuns,
  benchmarkTasks,
  benchmarkTrials,
  benchmarks,
  runs,
  scorers,
} from '../db/schema';
import type { BenchmarkRunStatus, BenchmarkTrialStatus, RunDto } from '../shared/types';
import { AppError } from '../shared/errors';
import { writeAudit } from './audit';
import { isHarnessAvailable } from './harness/registry';
import { newId, uuid } from './ids';
import { parseJson } from './json';
import { enqueueRun, requestRunCancel } from './runs';
import {
  dispatchScorer,
  dispatchScorerDeterministic,
  type ScorerJudgeConfig,
} from './scorers';
import { createWorkItem, transitionWorkItem, type EventPublisher } from './work-items';

/**
 * A configuration is what a benchmark compares. `harness` is the only field
 * that changes execution today: `model` and `runner` are recorded on the trial
 * for display, but `enqueueRun` does not accept them and the worker does not
 * read them, so two configurations that differ only by model or runner would
 * execute identically and the comparison would be a lie.
 */
export interface BenchmarkConfiguration {
  harness: string;
  model: string | null;
  runner: string | null;
  /** Display label; defaults to the harness name. */
  label: string;
}

export interface BenchmarkTaskDto {
  id: string;
  benchmarkId: string;
  name: string;
  prompt: string;
  correctnessCriteria: string;
  sourceRunId: string | null;
}

export interface BenchmarkDto {
  id: string;
  uid: string;
  factoryId: string;
  name: string;
  description: string;
  agentId: string | null;
  sourcePath: string | null;
  tasks?: BenchmarkTaskDto[];
}

export interface BenchmarkRunDto {
  id: string;
  uid: string;
  benchmarkId: string;
  status: BenchmarkRunStatus;
  configurations: BenchmarkConfiguration[];
  scorerIds: string[];
  repetitions: number;
  concurrency: number;
  totalCostCents: number;
  startedAt: string | null;
  finishedAt: string | null;
}

export interface BenchmarkTrialDto {
  id: string;
  benchmarkRunId: string;
  taskId: string;
  taskName: string | null;
  configuration: BenchmarkConfiguration;
  runId: string | null;
  runUid: string | null;
  status: BenchmarkTrialStatus;
  score: number | null;
  costCents: number;
  error: string | null;
}

type BenchmarkRow = typeof benchmarks.$inferSelect;
type BenchmarkTaskRow = typeof benchmarkTasks.$inferSelect;
type BenchmarkRunRow = typeof benchmarkRuns.$inferSelect;
type BenchmarkTrialRow = typeof benchmarkTrials.$inferSelect;
type Tx = Parameters<Parameters<Db['transaction']>[0]>[0];

const MAX_CONFIGURATIONS = 8;
const MAX_REPETITIONS = 20;
const MAX_CONCURRENCY = 8;

function toTaskDto(row: BenchmarkTaskRow): BenchmarkTaskDto {
  return {
    id: row.id,
    benchmarkId: row.benchmarkId,
    name: row.name,
    prompt: row.prompt,
    correctnessCriteria: row.correctnessCriteria,
    sourceRunId: row.sourceRunId,
  };
}

function toBenchmarkDto(row: BenchmarkRow): BenchmarkDto {
  return {
    id: row.id,
    uid: row.uid,
    factoryId: row.factoryId,
    name: row.name,
    description: row.description,
    agentId: row.agentId,
    sourcePath: row.sourcePath,
  };
}

export function toRunDto(row: BenchmarkRunRow): BenchmarkRunDto {
  return {
    id: row.id,
    uid: row.uid,
    benchmarkId: row.benchmarkId,
    status: row.status as BenchmarkRunStatus,
    configurations: parseJson<BenchmarkConfiguration[]>(row.configurations, []),
    scorerIds: parseJson<string[]>(row.scorerIds, []),
    repetitions: row.repetitions,
    concurrency: row.concurrency,
    totalCostCents: row.totalCostCents,
    startedAt: row.startedAt,
    finishedAt: row.finishedAt,
  };
}

/** Normalizes a stored configuration, tolerating a row written before a field existed. */
export function trialConfiguration(stored: string): BenchmarkConfiguration {
  const raw = parseJson<Partial<BenchmarkConfiguration>>(stored, {});
  const harness = typeof raw.harness === 'string' && raw.harness.length > 0 ? raw.harness : 'demo';
  return {
    harness,
    model: typeof raw.model === 'string' ? raw.model : null,
    runner: typeof raw.runner === 'string' ? raw.runner : null,
    label: typeof raw.label === 'string' && raw.label.length > 0 ? raw.label : harness,
  };
}

function toTrialDto(row: BenchmarkTrialRow, taskName: string | null, runUid: string | null): BenchmarkTrialDto {
  return {
    id: row.id,
    benchmarkRunId: row.benchmarkRunId,
    taskId: row.taskId,
    taskName,
    configuration: trialConfiguration(row.configuration),
    runId: row.runId,
    runUid,
    status: row.status as BenchmarkTrialStatus,
    score: row.score,
    costCents: row.costCents,
    error: row.error,
  };
}

function isUniqueViolation(error: unknown): boolean {
  return error instanceof Error && /UNIQUE constraint failed: benchmarks\./.test(error.message);
}

/**
 * Enforces the launch rules the plan spells out: at least two configurations,
 * each naming a harness, all distinct, and — because only `harness` changes
 * execution — no two sharing a harness.
 */
export function normalizeConfigurations(input: readonly BenchmarkConfiguration[]): BenchmarkConfiguration[] {
  if (input.length < 2) {
    throw new AppError('invalid_request', 'A benchmark launch needs at least two configurations', 400);
  }
  if (input.length > MAX_CONFIGURATIONS) {
    throw new AppError(
      'invalid_request',
      `A benchmark launch allows at most ${MAX_CONFIGURATIONS} configurations`,
      400,
    );
  }
  const normalized = input.map((candidate) => {
    const harness = (candidate.harness ?? '').trim();
    if (harness.length === 0) {
      throw new AppError('invalid_request', 'Every configuration must name a harness', 400);
    }
    const label = candidate.label?.trim() || harness;
    return {
      harness,
      model: candidate.model?.trim() || null,
      runner: candidate.runner?.trim() || null,
      label,
    };
  });

  const seen = new Set<string>();
  for (const config of normalized) {
    const key = `${config.harness}\u0000${config.model ?? ''}\u0000${config.runner ?? ''}`;
    if (seen.has(key)) {
      throw new AppError('invalid_request', 'Benchmark configurations must be distinct', 400);
    }
    seen.add(key);
  }
  const harnesses = new Set(normalized.map((config) => config.harness));
  if (harnesses.size !== normalized.length) {
    throw new AppError(
      'invalid_request',
      'model and runner are recorded, not executed; configurations must differ by harness',
      400,
    );
  }
  // The per-task grid keys on the label, so duplicates would merge two columns.
  const labels = new Set(normalized.map((config) => config.label));
  if (labels.size !== normalized.length) {
    throw new AppError('invalid_request', 'Every configuration needs a distinct label', 400);
  }
  return normalized;
}

export interface CreateBenchmarkTaskInput {
  name: string;
  prompt: string;
  correctnessCriteria?: string;
  sourceRunId?: string | null;
}

export interface CreateBenchmarkInput {
  factoryId: string;
  name: string;
  description?: string;
  agentId?: string | null;
  tasks?: CreateBenchmarkTaskInput[];
  actorUserId?: string | null;
}

/**
 * A task may point at the run it was distilled from, but only one of this
 * factory's runs: an unknown id would surface as a foreign-key 500 and a foreign
 * run would leak into the task DTO.
 */
function assertSourceRun(db: Db, factoryId: string, sourceRunId: string | null | undefined): void {
  if (!sourceRunId) return;
  const run = db.select().from(runs).where(eq(runs.id, sourceRunId)).get();
  if (!run || run.factoryId !== factoryId) {
    throw new AppError('invalid_request', 'sourceRunId must name a run in this factory', 400);
  }
}

function insertTask(tx: Tx, benchmarkId: string, input: CreateBenchmarkTaskInput): string {
  const id = newId.benchmarkTask();
  tx.insert(benchmarkTasks)
    .values({
      id,
      benchmarkId,
      name: input.name.trim(),
      prompt: input.prompt.trim(),
      correctnessCriteria: input.correctnessCriteria ?? '',
      sourceRunId: input.sourceRunId ?? null,
    })
    .run();
  return id;
}

export function createBenchmark(db: Db, input: CreateBenchmarkInput): BenchmarkDto {
  const name = input.name.trim();
  if (name.length === 0) {
    throw new AppError('invalid_request', 'A benchmark must have a name', 400);
  }
  if (input.agentId) {
    const agent = db.select().from(agents).where(eq(agents.id, input.agentId)).get();
    if (!agent || agent.factoryId !== input.factoryId) {
      throw new AppError('invalid_request', 'Benchmark agent does not belong to this factory', 400);
    }
    if (agent.agentType !== 'IMPLEMENT') {
      throw new AppError(
        'invalid_request',
        `Benchmark agent type ${agent.agentType} cannot run an IMPLEMENT stage`,
        400,
      );
    }
  }
  for (const task of input.tasks ?? []) {
    assertSourceRun(db, input.factoryId, task.sourceRunId);
  }
  const id = newId.benchmark();
  try {
    db.transaction((tx) => {
      tx.insert(benchmarks)
        .values({
          id,
          uid: uuid(),
          factoryId: input.factoryId,
          name,
          description: input.description ?? '',
          agentId: input.agentId ?? null,
          sourcePath: null,
        })
        .run();
      for (const task of input.tasks ?? []) {
        insertTask(tx, id, task);
      }
      writeAudit(tx, {
        actorUserId: input.actorUserId ?? null,
        action: 'benchmark.create',
        subjectType: 'benchmark',
        subjectId: id,
        detail: { name, factoryId: input.factoryId, tasks: input.tasks?.length ?? 0 },
      });
    });
  } catch (error) {
    if (isUniqueViolation(error)) {
      throw new AppError('conflict', 'A benchmark with that name already exists', 409);
    }
    throw error;
  }
  return toBenchmarkDto(db.select().from(benchmarks).where(eq(benchmarks.id, id)).get()!);
}

export interface UpdateBenchmarkInput {
  name?: string;
  description?: string;
  agentId?: string | null;
  actorUserId?: string | null;
}

export function updateBenchmark(db: Db, benchmarkId: string, patch: UpdateBenchmarkInput): BenchmarkDto {
  const existing = db.select().from(benchmarks).where(eq(benchmarks.id, benchmarkId)).get();
  if (!existing) throw new AppError('resource_not_found', 'Benchmark not found', 404);
  if (existing.sourcePath) {
    throw new AppError(
      'conflict',
      'Definition-backed benchmarks are read-only; edit the definition file instead',
      409,
    );
  }
  if (patch.agentId) {
    const agent = db.select().from(agents).where(eq(agents.id, patch.agentId)).get();
    if (!agent || agent.factoryId !== existing.factoryId) {
      throw new AppError('invalid_request', 'Benchmark agent does not belong to this factory', 400);
    }
    if (agent.agentType !== 'IMPLEMENT') {
      throw new AppError(
        'invalid_request',
        `Benchmark agent type ${agent.agentType} cannot run an IMPLEMENT stage`,
        400,
      );
    }
  }
  // Clearing the agent is a change too: later trials would fail with "suite has
  // no agent", so it is blocked mid-run exactly like swapping it.
  if (patch.agentId !== undefined && patch.agentId !== existing.agentId) {
    const active = db
      .select({ id: benchmarkRuns.id })
      .from(benchmarkRuns)
      .where(
        and(
          eq(benchmarkRuns.benchmarkId, benchmarkId),
          inArray(benchmarkRuns.status, ['QUEUED', 'RUNNING']),
        ),
      )
      .get();
    if (active) {
      throw new AppError('conflict', 'The agent cannot change while a benchmark run is active', 409);
    }
  }
  const name = (patch.name ?? existing.name).trim();
  if (name.length === 0) {
    throw new AppError('invalid_request', 'A benchmark must have a name', 400);
  }
  try {
    db.transaction((tx) => {
      tx.update(benchmarks)
        .set({
          name,
          description: patch.description ?? existing.description,
          agentId: patch.agentId === undefined ? existing.agentId : patch.agentId,
        })
        .where(eq(benchmarks.id, benchmarkId))
        .run();
      writeAudit(tx, {
        actorUserId: patch.actorUserId ?? null,
        action: 'benchmark.update',
        subjectType: 'benchmark',
        subjectId: benchmarkId,
        detail: { fields: Object.keys(patch).filter((key) => key !== 'actorUserId') },
      });
    });
  } catch (error) {
    if (isUniqueViolation(error)) {
      throw new AppError('conflict', 'A benchmark with that name already exists', 409);
    }
    throw error;
  }
  return toBenchmarkDto(db.select().from(benchmarks).where(eq(benchmarks.id, benchmarkId)).get()!);
}

export function deleteBenchmark(db: Db, benchmarkId: string, actorUserId: string | null = null): void {
  const existing = db.select().from(benchmarks).where(eq(benchmarks.id, benchmarkId)).get();
  if (!existing) throw new AppError('resource_not_found', 'Benchmark not found', 404);
  if (existing.sourcePath) {
    throw new AppError(
      'conflict',
      'Definition-backed benchmarks are read-only; edit the definition file instead',
      409,
    );
  }
  const run = db
    .select({ id: benchmarkRuns.id })
    .from(benchmarkRuns)
    .where(eq(benchmarkRuns.benchmarkId, benchmarkId))
    .get();
  if (run) {
    throw new AppError('conflict', 'This benchmark has runs; delete would destroy their results', 409);
  }
  db.transaction((tx) => {
    tx.delete(benchmarks).where(eq(benchmarks.id, benchmarkId)).run();
    writeAudit(tx, {
      actorUserId,
      action: 'benchmark.delete',
      subjectType: 'benchmark',
      subjectId: benchmarkId,
      detail: { name: existing.name },
    });
  });
}

export function addBenchmarkTask(
  db: Db,
  benchmarkId: string,
  input: CreateBenchmarkTaskInput,
  actorUserId: string | null = null,
): BenchmarkTaskDto {
  const existing = db.select().from(benchmarks).where(eq(benchmarks.id, benchmarkId)).get();
  if (!existing) throw new AppError('resource_not_found', 'Benchmark not found', 404);
  if (existing.sourcePath) {
    throw new AppError(
      'conflict',
      'Definition-backed benchmarks are read-only; edit the definition file instead',
      409,
    );
  }
  if (input.name.trim().length === 0 || input.prompt.trim().length === 0) {
    throw new AppError('invalid_request', 'A benchmark task needs a name and a prompt', 400);
  }
  assertSourceRun(db, existing.factoryId, input.sourceRunId);
  let id = '';
  db.transaction((tx) => {
    id = insertTask(tx, benchmarkId, input);
    writeAudit(tx, {
      actorUserId,
      action: 'benchmark.task_created',
      subjectType: 'benchmark_task',
      subjectId: id,
      detail: { benchmarkId, name: input.name.trim() },
    });
  });
  return toTaskDto(db.select().from(benchmarkTasks).where(eq(benchmarkTasks.id, id)).get()!);
}

export function deleteBenchmarkTask(
  db: Db,
  benchmarkId: string,
  taskId: string,
  actorUserId: string | null = null,
): void {
  const suite = db.select().from(benchmarks).where(eq(benchmarks.id, benchmarkId)).get();
  if (!suite) throw new AppError('resource_not_found', 'Benchmark not found', 404);
  if (suite.sourcePath) {
    throw new AppError(
      'conflict',
      'Definition-backed benchmarks are read-only; edit the definition file instead',
      409,
    );
  }
  const task = db
    .select()
    .from(benchmarkTasks)
    .where(and(eq(benchmarkTasks.id, taskId), eq(benchmarkTasks.benchmarkId, benchmarkId)))
    .get();
  if (!task) throw new AppError('resource_not_found', 'Benchmark task not found', 404);
  // Trials cascade from the task, so deleting one that ran would erase results.
  const trial = db
    .select({ id: benchmarkTrials.id })
    .from(benchmarkTrials)
    .where(eq(benchmarkTrials.taskId, taskId))
    .get();
  if (trial) {
    throw new AppError('conflict', 'This task has trials; delete would destroy their results', 409);
  }
  db.transaction((tx) => {
    tx.delete(benchmarkTasks).where(eq(benchmarkTasks.id, taskId)).run();
    writeAudit(tx, {
      actorUserId,
      action: 'benchmark.task_deleted',
      subjectType: 'benchmark_task',
      subjectId: taskId,
      detail: { benchmarkId, name: task.name },
    });
  });
}

export function listBenchmarks(db: Db, factoryId: string): BenchmarkDto[] {
  return db
    .select()
    .from(benchmarks)
    .where(eq(benchmarks.factoryId, factoryId))
    .all()
    .map(toBenchmarkDto)
    .sort((a, b) => a.name.localeCompare(b.name));
}

export function findBenchmarkByUid(db: Db, factoryId: string, uid: string): BenchmarkDto | null {
  const row = db
    .select()
    .from(benchmarks)
    .where(and(eq(benchmarks.factoryId, factoryId), eq(benchmarks.uid, uid)))
    .get();
  return row ? toBenchmarkDto(row) : null;
}

export function listBenchmarkTasks(db: Db, benchmarkId: string): BenchmarkTaskDto[] {
  return db
    .select()
    .from(benchmarkTasks)
    .where(eq(benchmarkTasks.benchmarkId, benchmarkId))
    .orderBy(sql`rowid`)
    .all()
    .map(toTaskDto);
}

/**
 * Trials in creation order. A prefixed ULID is only monotonic within one
 * millisecond when built with a monotonic factory, so ids from one launch are
 * not reliably ordered; the implicit `rowid` is.
 */
function trialsOf(db: Db, benchmarkRunId: string): BenchmarkTrialRow[] {
  return db
    .select()
    .from(benchmarkTrials)
    .where(eq(benchmarkTrials.benchmarkRunId, benchmarkRunId))
    .orderBy(sql`rowid`)
    .all();
}

export function listBenchmarkRuns(db: Db, benchmarkId: string): BenchmarkRunDto[] {
  return db
    .select()
    .from(benchmarkRuns)
    .where(eq(benchmarkRuns.benchmarkId, benchmarkId))
    .all()
    .map(toRunDto)
    .sort((a, b) => (b.startedAt ?? '').localeCompare(a.startedAt ?? '') || b.uid.localeCompare(a.uid));
}

export function findBenchmarkRunByUid(
  db: Db,
  benchmarkId: string,
  uid: string,
): BenchmarkRunDto | null {
  const row = db
    .select()
    .from(benchmarkRuns)
    .where(and(eq(benchmarkRuns.benchmarkId, benchmarkId), eq(benchmarkRuns.uid, uid)))
    .get();
  return row ? toRunDto(row) : null;
}

export function getBenchmarkRun(db: Db, benchmarkRunId: string): BenchmarkRunDto | null {
  const row = db.select().from(benchmarkRuns).where(eq(benchmarkRuns.id, benchmarkRunId)).get();
  return row ? toRunDto(row) : null;
}

export function listTrials(db: Db, benchmarkRunId: string): BenchmarkTrialDto[] {
  const run = db.select().from(benchmarkRuns).where(eq(benchmarkRuns.id, benchmarkRunId)).get();
  const taskNames = new Map(
    (run ? listBenchmarkTasks(db, run.benchmarkId) : []).map((task) => [task.id, task.name]),
  );
  const rows = trialsOf(db, benchmarkRunId);
  const runIds = rows
    .map((row) => row.runId)
    .filter((id): id is string => typeof id === 'string' && id.length > 0);
  const runUids = new Map(
    (runIds.length > 0 ? db.select().from(runs).where(inArray(runs.id, runIds)).all() : []).map(
      (row) => [row.id, row.uid],
    ),
  );
  return rows.map((row) =>
    toTrialDto(
      row,
      taskNames.get(row.taskId) ?? null,
      row.runId ? (runUids.get(row.runId) ?? null) : null,
    ),
  );
}

export interface LaunchBenchmarkInput {
  benchmarkId: string;
  configurations: BenchmarkConfiguration[];
  scorerIds: string[];
  repetitions?: number;
  concurrency?: number;
  actorUserId?: string | null;
}

function validatePositiveInt(value: number, field: string, max: number): number {
  if (!Number.isInteger(value) || value < 1 || value > max) {
    throw new AppError('invalid_request', `${field} must be an integer from 1 to ${max}`, 400);
  }
  return value;
}

/**
 * Creates the benchmark run and its trials, then starts as many as
 * `concurrency` allows. It returns immediately: trial progress is driven by the
 * run-finished hook, never by polling.
 */
export function launchBenchmark(
  db: Db,
  events: EventPublisher,
  input: LaunchBenchmarkInput,
): BenchmarkRunDto {
  const suite = db.select().from(benchmarks).where(eq(benchmarks.id, input.benchmarkId)).get();
  if (!suite) throw new AppError('resource_not_found', 'Benchmark not found', 404);

  const tasks = db
    .select()
    .from(benchmarkTasks)
    .where(eq(benchmarkTasks.benchmarkId, suite.id))
    .orderBy(sql`rowid`)
    .all();
  if (tasks.length === 0) {
    throw new AppError('invalid_request', 'A benchmark needs at least one task before it can run', 400);
  }

  if (!suite.agentId) {
    throw new AppError('invalid_request', 'A benchmark must be bound to an agent before it can run', 400);
  }
  const agent = db.select().from(agents).where(eq(agents.id, suite.agentId)).get();
  if (!agent || agent.factoryId !== suite.factoryId) {
    throw new AppError('invalid_request', 'Benchmark agent does not belong to this factory', 400);
  }
  // A trial runs at IMPLEMENT, so a suite bound to any other agent type would
  // pass launch and fail every trial.
  if (agent.agentType !== 'IMPLEMENT') {
    throw new AppError(
      'invalid_request',
      `Benchmark agent type ${agent.agentType} cannot run an IMPLEMENT stage`,
      400,
    );
  }

  const configurations = normalizeConfigurations(input.configurations);
  const repetitions = validatePositiveInt(input.repetitions ?? 1, 'repetitions', MAX_REPETITIONS);
  const concurrency = validatePositiveInt(input.concurrency ?? 1, 'concurrency', MAX_CONCURRENCY);

  const scorerIds = [...new Set(input.scorerIds)];
  for (const scorerId of scorerIds) {
    const scorer = db.select().from(scorers).where(eq(scorers.id, scorerId)).get();
    if (!scorer || scorer.factoryId !== suite.factoryId) {
      throw new AppError('invalid_request', 'A selected scorer does not belong to this factory', 400);
    }
  }

  const runId = newId.benchmarkRun();
  const uid = uuid();
  const trialSpecs: { id: string; taskId: string; configuration: BenchmarkConfiguration }[] = [];
  for (const task of tasks) {
    for (const configuration of configurations) {
      for (let repetition = 0; repetition < repetitions; repetition += 1) {
        trialSpecs.push({ id: newId.benchmarkTrial(), taskId: task.id, configuration });
      }
    }
  }

  db.transaction((tx) => {
    tx.insert(benchmarkRuns)
      .values({
        id: runId,
        uid,
        benchmarkId: suite.id,
        status: 'QUEUED',
        configurations: JSON.stringify(configurations),
        scorerIds: JSON.stringify(scorerIds),
        repetitions,
        concurrency,
        totalCostCents: 0,
        startedAt: null,
        finishedAt: null,
      })
      .run();
    for (const spec of trialSpecs) {
      tx.insert(benchmarkTrials)
        .values({
          id: spec.id,
          benchmarkRunId: runId,
          taskId: spec.taskId,
          configuration: JSON.stringify(spec.configuration),
          runId: null,
          status: 'PENDING',
          score: null,
          costCents: 0,
          error: null,
        })
        .run();
    }
    writeAudit(tx, {
      actorUserId: input.actorUserId ?? null,
      action: 'benchmark.launch',
      subjectType: 'benchmark_run',
      subjectId: runId,
      detail: {
        benchmarkId: suite.id,
        uid,
        configurations,
        scorerIds,
        repetitions,
        concurrency,
        trials: trialSpecs.length,
      },
    });
  });

  advanceBenchmarkRun(db, events, runId);
  return getBenchmarkRun(db, runId)!;
}

function setRunStatus(
  db: Db,
  run: BenchmarkRunRow,
  status: BenchmarkRunStatus,
  extra: Partial<typeof benchmarkRuns.$inferInsert> = {},
): void {
  db.transaction((tx) => {
    tx.update(benchmarkRuns).set({ status, ...extra }).where(eq(benchmarkRuns.id, run.id)).run();
    writeAudit(tx, {
      actorUserId: null,
      action: 'benchmark.status_changed',
      subjectType: 'benchmark_run',
      subjectId: run.id,
      detail: { from: run.status, to: status, uid: run.uid },
    });
  });
}

function markTrialFailed(db: Db, trialId: string, error: string): void {
  db.transaction((tx) => {
    tx.update(benchmarkTrials)
      .set({ status: 'FAILED', error })
      .where(eq(benchmarkTrials.id, trialId))
      .run();
    writeAudit(tx, {
      actorUserId: null,
      action: 'benchmark.trial_failed',
      subjectType: 'benchmark_trial',
      subjectId: trialId,
      detail: { error },
    });
  });
}

/**
 * Starts the next PENDING trial, or records why it cannot start. Returns true
 * when a real run was enqueued.
 */
function startTrial(
  db: Db,
  events: EventPublisher,
  run: BenchmarkRunRow,
  trial: BenchmarkTrialRow,
): boolean {
  const task = db.select().from(benchmarkTasks).where(eq(benchmarkTasks.id, trial.taskId)).get();
  if (!task) {
    markTrialFailed(db, trial.id, 'benchmark task no longer exists');
    return false;
  }
  const suite = db.select().from(benchmarks).where(eq(benchmarks.id, run.benchmarkId)).get();
  if (!suite?.agentId) {
    markTrialFailed(db, trial.id, 'benchmark suite has no agent');
    return false;
  }
  const agent = db.select().from(agents).where(eq(agents.id, suite.agentId)).get();
  if (!agent) {
    markTrialFailed(db, trial.id, 'benchmark agent no longer exists');
    return false;
  }
  const configuration = trialConfiguration(trial.configuration);
  if (!isHarnessAvailable(configuration.harness)) {
    // No run row is created: the trial fails with the honest reason instead of
    // producing a score for work that never executed.
    markTrialFailed(db, trial.id, `harness unavailable: ${configuration.harness}`);
    return false;
  }

  let itemId: string | null = null;
  let enqueuedRunId: string | null = null;
  try {
    const item = createWorkItem(db, {
      factoryId: suite.factoryId,
      requesterUserId: null,
      title: `${suite.name}: ${task.name}`,
      prompt: task.prompt,
      sourceType: 'API',
      labels: ['benchmark'],
      sourceRef: { benchmarkRunId: run.id, trialId: trial.id },
    });
    itemId = item.id;
    transitionWorkItem(db, events, {
      workItemId: item.id,
      actorUserId: null,
      toStage: 'IMPLEMENT',
      reason: `benchmark trial ${trial.id} started`,
    });
    const created = enqueueRun(db, events, {
      factoryId: suite.factoryId,
      workItemId: item.id,
      agentId: agent.id,
      stage: 'IMPLEMENT',
      title: task.name,
      prompt: task.prompt,
      source: 'MANUAL',
      createdByUserId: null,
      harness: configuration.harness,
      metadata: {
        benchmarkRunId: run.id,
        benchmarkRunUid: run.uid,
        trialId: trial.id,
        configuration,
      },
    });
    enqueuedRunId = created.id;
    // Inside the try: a failure here must fail the trial too, or the run would
    // wait on a PENDING trial that nothing will ever finish.
    db.transaction((tx) => {
      tx.update(benchmarkTrials)
        .set({ status: 'RUNNING', runId: created.id })
        .where(eq(benchmarkTrials.id, trial.id))
        .run();
      writeAudit(tx, {
        actorUserId: null,
        action: 'benchmark.trial_started',
        subjectType: 'benchmark_trial',
        subjectId: trial.id,
        detail: { benchmarkRunId: run.id, runUid: created.uid, harness: configuration.harness },
      });
    });
  } catch (error) {
    // Without this the trial stays PENDING and the benchmark run never
    // finalizes, because nothing will ever finish a run for it.
    const detail = error instanceof Error ? error.message : String(error);
    if (enqueuedRunId) {
      // The run is already committed and would execute unmeasured; cancel it.
      try {
        requestRunCancel(db, enqueuedRunId, null);
      } catch {
        // Best effort: the trial failure below is the record that matters.
      }
    }
    if (itemId) {
      try {
        // The guard makes the item inert, but leaving it ACTIVE would still
        // clutter the work list, so settle it here.
        transitionWorkItem(db, events, {
          workItemId: itemId,
          actorUserId: null,
          toStage: 'CANCELLED',
          toStatus: 'CANCELLED',
          toCheckpoint: 'NONE',
          reason: `benchmark trial ${trial.id} could not start`,
        });
      } catch {
        // The trial failure is the record that matters; the item is inert.
      }
    }
    markTrialFailed(db, trial.id, `could not start trial: ${detail}`);
    return false;
  }
  return true;
}

function finalizeIfComplete(db: Db, benchmarkRunId: string): void {
  const run = db.select().from(benchmarkRuns).where(eq(benchmarkRuns.id, benchmarkRunId)).get();
  if (!run) return;
  if (run.status === 'CANCELLED' || run.status === 'SUCCEEDED' || run.status === 'FAILED') return;
  const trials = trialsOf(db, run.id);
  if (trials.some((trial) => trial.status === 'PENDING' || trial.status === 'RUNNING')) return;
  const totalCostCents = trials.reduce((sum, trial) => sum + trial.costCents, 0);
  const anySucceeded = trials.some((trial) => trial.status === 'SUCCEEDED');
  setRunStatus(db, run, anySucceeded ? 'SUCCEEDED' : 'FAILED', {
    totalCostCents,
    finishedAt: run.finishedAt ?? new Date().toISOString(),
  });
}

/**
 * Starts pending trials up to the run's concurrency and finalizes the run once
 * nothing is left. Called at launch and after every trial run finishes, so
 * concurrency 1 (the default) yields a sequential run.
 */
export function advanceBenchmarkRun(db: Db, events: EventPublisher, benchmarkRunId: string): void {
  const run = db.select().from(benchmarkRuns).where(eq(benchmarkRuns.id, benchmarkRunId)).get();
  if (!run) return;
  if (run.status === 'CANCELLED' || run.status === 'SUCCEEDED' || run.status === 'FAILED') return;

  if (run.status === 'QUEUED') {
    setRunStatus(db, run, 'RUNNING', { startedAt: run.startedAt ?? new Date().toISOString() });
  }

  let running = trialsOf(db, run.id).filter((trial) => trial.status === 'RUNNING').length;
  for (const trial of trialsOf(db, run.id)) {
    if (running >= run.concurrency) break;
    if (trial.status !== 'PENDING') continue;
    if (startTrial(db, events, run, trial)) running += 1;
  }
  finalizeIfComplete(db, run.id);
}

function mean(values: readonly number[]): number | null {
  if (values.length === 0) return null;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

/**
 * A cancel marks a trial CANCELLED before its run stops, so the normal path
 * never copies the run's cost. It is still real spend, and a cancelled
 * benchmark must not under-report it.
 */
function recordCancelledTrialCost(db: Db, trial: BenchmarkTrialRow, run: RunDto): void {
  const costCents = run.costCents ?? 0;
  if (costCents <= 0) return;
  db.transaction((tx) => {
    tx.update(benchmarkTrials)
      .set({ costCents })
      .where(eq(benchmarkTrials.id, trial.id))
      .run();
    const spent = trialsOf(db, trial.benchmarkRunId)
      .map((row) => (row.id === trial.id ? costCents : row.costCents))
      .reduce((sum, value) => sum + value, 0);
    tx.update(benchmarkRuns)
      .set({ totalCostCents: spent })
      .where(eq(benchmarkRuns.id, trial.benchmarkRunId))
      .run();
    writeAudit(tx, {
      actorUserId: null,
      action: 'benchmark.trial_cost_recorded',
      subjectType: 'benchmark_trial',
      subjectId: trial.id,
      detail: { benchmarkRunId: trial.benchmarkRunId, runUid: run.uid, costCents },
    });
  });
}

/**
 * The run-finished hook. Scores a completed trial with the benchmark's selected
 * scorers, records the outcome, and starts the next trial. Idempotent: a trial
 * that is no longer RUNNING is ignored, so re-observing a run cannot double-score.
 */
export async function handleTrialRunFinished(
  db: Db,
  events: EventPublisher,
  run: RunDto,
  config: ScorerJudgeConfig = { liveMode: false },
): Promise<void> {
  const trialId = run.metadata.trialId;
  if (typeof trialId !== 'string' || trialId.length === 0) return;
  const trial = db.select().from(benchmarkTrials).where(eq(benchmarkTrials.id, trialId)).get();
  // The run carries this trial's id, so a PENDING trial with no runId yet is
  // this trial's own run: adopting it recovers a crash between enqueueing the
  // run and marking the trial RUNNING. Any other mismatch is not ours to score.
  if (!trial) return;
  const ownsRun = trial.runId === run.id || (trial.runId === null && trial.status === 'PENDING');
  if (!ownsRun) return;
  if (trial.status !== 'RUNNING' && trial.status !== 'PENDING') {
    if (trial.status === 'CANCELLED') recordCancelledTrialCost(db, trial, run);
    return;
  }
  if (trial.runId === null) {
    // Written before scoring: the scorer guard resolves the trial by run id, so
    // without this the dispatch below would be refused and the trial would end
    // up SUCCEEDED with no score.
    db.transaction((tx) => {
      tx.update(benchmarkTrials)
        .set({ runId: run.id })
        .where(eq(benchmarkTrials.id, trial.id))
        .run();
      writeAudit(tx, {
        actorUserId: null,
        action: 'benchmark.trial_adopted',
        subjectType: 'benchmark_trial',
        subjectId: trial.id,
        detail: { benchmarkRunId: trial.benchmarkRunId, runUid: run.uid },
      });
    });
  }
  const benchmarkRun = db
    .select()
    .from(benchmarkRuns)
    .where(eq(benchmarkRuns.id, trial.benchmarkRunId))
    .get();
  if (!benchmarkRun) return;

  const succeeded = run.status === 'SUCCEEDED';
  const scores: number[] = [];
  if (succeeded) {
    for (const scorerId of parseJson<string[]>(benchmarkRun.scorerIds, [])) {
      try {
        // Live mode suspends here; with it off the deterministic path runs to
        // completion synchronously, so the trial write below is still visible
        // to a caller that only awaited `finishRun`.
        scores.push(
          config.liveMode
            ? (await dispatchScorer(db, scorerId, run.id, null, config)).score
            : dispatchScorerDeterministic(db, scorerId, run.id, null).score,
        );
      } catch (error) {
        // One malformed scorer must not stop the trial from being recorded.
        console.error(`[benchmarks] scoring trial ${trial.id} with ${scorerId} failed:`, error);
      }
    }
  }
  const status: BenchmarkTrialStatus = succeeded
    ? 'SUCCEEDED'
    : run.status === 'CANCELLED'
      ? 'CANCELLED'
      : 'FAILED';

  db.transaction((tx) => {
    tx.update(benchmarkTrials)
      .set({
        status,
        runId: run.id,
        score: mean(scores),
        costCents: run.costCents ?? 0,
        error: succeeded ? null : (run.error ?? `run ${run.status.toLowerCase()}`),
      })
      .where(eq(benchmarkTrials.id, trial.id))
      .run();
    // A derived projection, so it shares the trial's audit row rather than
    // earning one of its own.
    const spent = trialsOf(db, trial.benchmarkRunId)
      .map((row) => (row.id === trial.id ? (run.costCents ?? 0) : row.costCents))
      .reduce((sum, value) => sum + value, 0);
    tx.update(benchmarkRuns)
      .set({ totalCostCents: spent })
      .where(eq(benchmarkRuns.id, benchmarkRun.id))
      .run();
    writeAudit(tx, {
      actorUserId: null,
      action: 'benchmark.trial_finished',
      subjectType: 'benchmark_trial',
      subjectId: trial.id,
      detail: {
        benchmarkRunId: benchmarkRun.id,
        runUid: run.uid,
        status,
        scorers: scores.length,
      },
    });
  });

  // A cancelled benchmark run keeps whatever finished before the cancel.
  if (benchmarkRun.status === 'CANCELLED') return;
  advanceBenchmarkRun(db, events, benchmarkRun.id);
}

/**
 * Stops pending trials, marks the benchmark run cancelled, and preserves every
 * trial that already finished (and its score). A trial that is still running has
 * its run flagged for cancellation; the worker stops it, and the run-finished
 * hook then leaves the already-CANCELLED trial alone.
 */
export function cancelBenchmarkRun(
  db: Db,
  benchmarkRunId: string,
  actorUserId: string | null = null,
): BenchmarkRunDto {
  const run = db.select().from(benchmarkRuns).where(eq(benchmarkRuns.id, benchmarkRunId)).get();
  if (!run) throw new AppError('resource_not_found', 'Benchmark run not found', 404);
  if (run.status === 'CANCELLED') return toRunDto(run);
  if (run.status === 'SUCCEEDED' || run.status === 'FAILED') {
    throw new AppError('conflict', `Benchmark run is already ${run.status}`, 409);
  }

  const trials = trialsOf(db, run.id);
  const totalCostCents = trials.reduce((sum, trial) => sum + trial.costCents, 0);
  const inFlight = trials.filter((trial) => trial.status === 'RUNNING' && trial.runId);
  const stopped = trials.filter((trial) => trial.status === 'PENDING' || trial.status === 'RUNNING');

  db.transaction((tx) => {
    tx.update(benchmarkRuns)
      .set({
        status: 'CANCELLED',
        totalCostCents,
        finishedAt: run.finishedAt ?? new Date().toISOString(),
      })
      .where(eq(benchmarkRuns.id, run.id))
      .run();
    for (const trial of stopped) {
      tx.update(benchmarkTrials)
        .set({
          status: 'CANCELLED',
          error: trial.status === 'RUNNING' ? 'benchmark run cancelled' : trial.error,
        })
        .where(eq(benchmarkTrials.id, trial.id))
        .run();
      writeAudit(tx, {
        actorUserId,
        action: 'benchmark.trial_cancelled',
        subjectType: 'benchmark_trial',
        subjectId: trial.id,
        detail: { benchmarkRunId: run.id, previousStatus: trial.status },
      });
    }
    writeAudit(tx, {
      actorUserId,
      action: 'benchmark.cancel',
      subjectType: 'benchmark_run',
      subjectId: run.id,
      detail: {
        uid: run.uid,
        stoppedTrials: stopped.length,
        preservedTrials: trials.length - stopped.length,
      },
    });
  });

  // Flags the in-flight runs so the worker aborts them. The trial rows are
  // already CANCELLED, so a late completion cannot score them.
  for (const trial of inFlight) {
    if (trial.runId) requestRunCancel(db, trial.runId, actorUserId);
  }
  return getBenchmarkRun(db, run.id)!;
}
