import { createHash } from 'node:crypto';
import { and, count, desc, eq } from 'drizzle-orm';
import type { Config } from '../shared/config';
import type { Db } from '../db/client';
import {
  agents,
  benchmarkRuns,
  benchmarkTrials,
  runs as runsTable,
  scorerResults,
  scorers,
} from '../db/schema';
import type {
  ArtifactDto,
  RunDto,
  ScorerDto,
  ScorerLabelDto,
  ScorerMetricsDto,
  ScorerResultDto,
} from '../shared/types';
import { AppError } from '../shared/errors';
import { listArtifactsForRun } from './artifacts';
import { writeAudit } from './audit';
import { newId, uuid } from './ids';
import { parseJson } from './json';
import { judgeLive, type LiveJudgeConfig } from './live/judge';
import { redact } from './live/http';
import { isBenchmarkRun, median } from './metrics';
import { getRun, isTerminalRunStatus } from './runs';
import { judge, type ScorerVerdict } from './scorer-judge';

/**
 * The config the scorer judge reads. `Config` satisfies it structurally, so a
 * caller passes the config it already holds. The default keeps every existing
 * caller on the deterministic path without reaching into `process.env`.
 */
export type ScorerJudgeConfig = LiveJudgeConfig &
  Pick<
    Config,
    | 'anthropicApiKey'
    | 'githubToken'
    | 'slackBotToken'
    | 'sessionSecret'
    | 'secretKey'
  >;

const DETERMINISTIC_ONLY: ScorerJudgeConfig = { liveMode: false };

function scorerUsesLiveJudge(scorer: ScorerDto, config: ScorerJudgeConfig): boolean {
  return config.liveMode && typeof scorer.model === 'string' && scorer.model.trim() !== '';
}

function judgeSecrets(config: ScorerJudgeConfig): Array<string | undefined> {
  return [
    config.openaiApiKey,
    config.anthropicApiKey,
    config.githubToken,
    config.slackBotToken,
    config.sessionSecret,
    config.secretKey,
  ];
}

/** A provider error body may echo a key, so every logged reason is redacted. */
function scoringFailure(
  error: unknown,
  secrets: Array<string | undefined | null>,
): Error {
  const message = redact(error instanceof Error ? error.message : String(error), secrets);
  const safe = new Error(message);
  if (error instanceof Error && error.stack) {
    safe.stack = redact(error.stack, secrets);
  }
  return safe;
}

type ScorerRow = typeof scorers.$inferSelect;
type ScorerResultRow = typeof scorerResults.$inferSelect;
type Tx = Parameters<Parameters<Db['transaction']>[0]>[0];

export interface ScorerLabelInput {
  value: string;
  description?: string;
  score: number;
}

export interface CreateScorerInput {
  factoryId: string;
  name: string;
  description?: string;
  agentNames?: string[];
  labels: ScorerLabelInput[];
  passingScore: number;
  samplingRate?: number;
  model?: string | null;
  selfImprovement?: boolean;
  instructions?: string;
  enabled?: boolean;
  sourcePath?: string | null;
  actorUserId?: string | null;
}

export type UpdateScorerInput = Partial<Omit<CreateScorerInput, 'factoryId'>>;

function labelSet(labels: readonly ScorerLabelInput[]): ScorerLabelDto[] {
  return labels.map((label) => ({
    value: label.value.trim(),
    description: label.description ?? '',
    score: label.score,
  }));
}

/**
 * Enforces the vendored `scorer.schema.json` invariants the database cannot
 * express: unique values, 1–20 labels, and a label on each side of the passing
 * score. A definition-backed scorer gets the same checks from Ajv; this is the
 * runtime path for scorers created through the API and the seed.
 */
export function validateScorerLabels(
  labels: readonly ScorerLabelDto[],
  passingScore: number,
): ScorerLabelDto[] {
  if (labels.length < 1) {
    throw new AppError('invalid_request', 'A scorer must define at least one label', 400);
  }
  if (labels.length > 20) {
    throw new AppError('invalid_request', 'A scorer may define at most 20 labels', 400);
  }
  const seen = new Set<string>();
  for (const label of labels) {
    if (!Number.isFinite(label.score) || label.score < 0 || label.score > 1) {
      throw new AppError('invalid_request', 'Label scores must be between 0 and 1', 400);
    }
    if (label.value.length === 0) {
      throw new AppError('invalid_request', 'Label values must not be empty', 400);
    }
    if (seen.has(label.value)) {
      throw new AppError('invalid_request', 'Label values must be unique', 400);
    }
    seen.add(label.value);
  }
  if (!Number.isFinite(passingScore) || passingScore < 0 || passingScore > 1) {
    throw new AppError('invalid_request', 'passingScore must be between 0 and 1', 400);
  }
  if (!labels.some((label) => label.score >= passingScore)) {
    throw new AppError(
      'invalid_request',
      'A scorer must have at least one label scoring at or above passingScore',
      400,
    );
  }
  if (!labels.some((label) => label.score < passingScore)) {
    throw new AppError(
      'invalid_request',
      'A scorer must have at least one label scoring below passingScore',
      400,
    );
  }
  return [...labels];
}

/** The verdict must be a label the owning scorer actually declares. */
export function assertScorerVerdict(scorer: Pick<ScorerDto, 'labels' | 'passingScore'>, verdict: ScorerVerdict): void {
  const label = scorer.labels.find((candidate) => candidate.value === verdict.classification);
  if (!label) {
    throw new AppError(
      'invalid_request',
      'Scorer verdict classification is not one of the scorer labels',
      400,
    );
  }
  if (!Number.isFinite(verdict.score) || Math.abs(label.score - verdict.score) > 1e-9) {
    throw new AppError('invalid_request', 'Scorer verdict score does not match its label', 400);
  }
  if (verdict.passing !== (label.score >= scorer.passingScore)) {
    throw new AppError('invalid_request', 'Scorer verdict passing flag does not match its score', 400);
  }
}

function toScorerDto(row: ScorerRow): ScorerDto {
  return {
    id: row.id,
    uid: row.uid,
    factoryId: row.factoryId,
    name: row.name,
    description: row.description,
    agentNames: parseJson<string[]>(row.agentNames, []),
    labels: parseJson<ScorerLabelDto[]>(row.labels, []).map((label) => ({
      value: label.value,
      description: label.description ?? '',
      score: label.score,
    })),
    passingScore: row.passingScore,
    samplingRate: row.samplingRate,
    model: row.model,
    selfImprovement: row.selfImprovement,
    instructions: row.instructions,
    enabled: row.enabled,
    sourcePath: row.sourcePath,
  };
}

function toResultDto(row: ScorerResultRow): ScorerResultDto {
  return {
    id: row.id,
    scorerId: row.scorerId,
    runId: row.runId,
    classification: row.classification,
    score: row.score,
    passing: row.passing,
    reasoning: row.reasoning,
    createdAt: row.createdAt,
  };
}

function isUniqueViolation(error: unknown): boolean {
  return error instanceof Error && /UNIQUE constraint failed: scorers\./.test(error.message);
}

function validateSamplingRate(value: number): number {
  if (!Number.isInteger(value) || value < 0 || value > 100) {
    throw new AppError('invalid_request', 'samplingRate must be an integer percent from 0 to 100', 400);
  }
  return value;
}

function insertScorer(tx: Tx, input: CreateScorerInput, labelValues: ScorerLabelDto[]): string {
  const id = newId.scorer();
  tx.insert(scorers)
    .values({
      id,
      uid: uuid(),
      factoryId: input.factoryId,
      name: input.name.trim(),
      description: input.description ?? '',
      agentNames: JSON.stringify(input.agentNames ?? []),
      labels: JSON.stringify(labelValues),
      passingScore: input.passingScore,
      samplingRate: input.samplingRate ?? 10,
      model: input.model ?? null,
      selfImprovement: input.selfImprovement ?? false,
      instructions: input.instructions ?? '',
      enabled: input.enabled ?? true,
      sourcePath: input.sourcePath ?? null,
    })
    .run();
  writeAudit(tx, {
    actorUserId: input.actorUserId ?? null,
    action: 'scorer.create',
    subjectType: 'scorer',
    subjectId: id,
    detail: { name: input.name.trim(), factoryId: input.factoryId },
  });
  return id;
}

export function createScorer(db: Db, input: CreateScorerInput): ScorerDto {
  const labels = validateScorerLabels(labelSet(input.labels), input.passingScore);
  const samplingRate = validateSamplingRate(input.samplingRate ?? 10);
  const name = input.name.trim();
  if (name.length === 0) {
    throw new AppError('invalid_request', 'A scorer must have a name', 400);
  }
  let id: string;
  try {
    id = db.transaction((tx) =>
      insertScorer(tx, { ...input, name, samplingRate }, labels),
    );
  } catch (error) {
    if (isUniqueViolation(error)) {
      throw new AppError('conflict', 'A scorer with that name already exists', 409);
    }
    throw error;
  }
  return toScorerDto(db.select().from(scorers).where(eq(scorers.id, id)).get()!);
}

export function updateScorer(db: Db, scorerId: string, patch: UpdateScorerInput): ScorerDto {
  const existing = db.select().from(scorers).where(eq(scorers.id, scorerId)).get();
  if (!existing) throw new AppError('resource_not_found', 'Scorer not found', 404);
  if (existing.sourcePath) {
    throw new AppError(
      'conflict',
      'Definition-backed scorers are read-only; edit the definition file instead',
      409,
    );
  }
  const labels = validateScorerLabels(
    labelSet(patch.labels ?? parseJson<ScorerLabelDto[]>(existing.labels, [])),
    patch.passingScore ?? existing.passingScore,
  );
  const samplingRate = validateSamplingRate(patch.samplingRate ?? existing.samplingRate);
  const name = (patch.name ?? existing.name).trim();
  if (name.length === 0) {
    throw new AppError('invalid_request', 'A scorer must have a name', 400);
  }
  try {
    db.transaction((tx) => {
      tx.update(scorers)
        .set({
          name,
          description: patch.description ?? existing.description,
          agentNames: JSON.stringify(patch.agentNames ?? parseJson<string[]>(existing.agentNames, [])),
          labels: JSON.stringify(labels),
          passingScore: patch.passingScore ?? existing.passingScore,
          samplingRate,
          model: patch.model === undefined ? existing.model : patch.model,
          selfImprovement: patch.selfImprovement ?? existing.selfImprovement,
          instructions: patch.instructions ?? existing.instructions,
          enabled: patch.enabled ?? existing.enabled,
          sourcePath: patch.sourcePath === undefined ? existing.sourcePath : patch.sourcePath,
        })
        .where(eq(scorers.id, scorerId))
        .run();
      writeAudit(tx, {
        actorUserId: patch.actorUserId ?? null,
        action: 'scorer.update',
        subjectType: 'scorer',
        subjectId: scorerId,
        detail: { fields: Object.keys(patch).filter((key) => key !== 'actorUserId') },
      });
    });
  } catch (error) {
    if (isUniqueViolation(error)) {
      throw new AppError('conflict', 'A scorer with that name already exists', 409);
    }
    throw error;
  }
  return toScorerDto(db.select().from(scorers).where(eq(scorers.id, scorerId)).get()!);
}

export function deleteScorer(db: Db, scorerId: string, actorUserId: string | null = null): void {
  const existing = db.select().from(scorers).where(eq(scorers.id, scorerId)).get();
  if (!existing) throw new AppError('resource_not_found', 'Scorer not found', 404);
  if (existing.sourcePath) {
    throw new AppError(
      'conflict',
      'Definition-backed scorers are read-only; edit the definition file instead',
      409,
    );
  }
  db.transaction((tx) => {
    tx.delete(scorers).where(eq(scorers.id, scorerId)).run();
    writeAudit(tx, {
      actorUserId,
      action: 'scorer.delete',
      subjectType: 'scorer',
      subjectId: scorerId,
      detail: { name: existing.name },
    });
  });
}

export function listScorers(db: Db, factoryId: string): ScorerDto[] {
  return db
    .select()
    .from(scorers)
    .where(eq(scorers.factoryId, factoryId))
    .all()
    .map(toScorerDto)
    .sort((a, b) => a.name.localeCompare(b.name));
}

export function findScorerByUid(db: Db, factoryId: string, uid: string): ScorerDto | null {
  const row = db
    .select()
    .from(scorers)
    .where(and(eq(scorers.factoryId, factoryId), eq(scorers.uid, uid)))
    .get();
  return row ? toScorerDto(row) : null;
}

export function getScorerById(db: Db, scorerId: string): ScorerDto | null {
  const row = db.select().from(scorers).where(eq(scorers.id, scorerId)).get();
  return row ? toScorerDto(row) : null;
}

/** Stable 0–99 bucket for a `(scorer, run)` pair; never random. */
export function samplingBucket(scorerId: string, runId: string): number {
  const digest = createHash('sha256').update(`${scorerId}:${runId}`).digest();
  return digest.readUInt32BE(0) % 100;
}

export function shouldSample(scorerId: string, runId: string, samplingRate: number): boolean {
  if (samplingRate <= 0) return false;
  if (samplingRate >= 100) return true;
  return samplingBucket(scorerId, runId) < samplingRate;
}

function agentNameForRun(db: Db, run: RunDto): string | null {
  return db.select().from(agents).where(eq(agents.id, run.agentId)).get()?.name ?? null;
}

function scorerAppliesToAgent(scorer: ScorerDto, agentName: string | null): boolean {
  return scorer.agentNames.length === 0 || (agentName !== null && scorer.agentNames.includes(agentName));
}

function resultForPair(tx: Tx, scorerId: string, runId: string): ScorerResultRow | undefined {
  return tx
    .select()
    .from(scorerResults)
    .where(and(eq(scorerResults.scorerId, scorerId), eq(scorerResults.runId, runId)))
    .get();
}

function upsertResult(
  tx: Tx,
  scorer: ScorerDto,
  run: RunDto,
  verdict: ScorerVerdict,
  createdAt: string,
): ScorerResultDto {
  tx.insert(scorerResults)
    .values({
      id: newId.scorerResult(),
      scorerId: scorer.id,
      runId: run.id,
      classification: verdict.classification,
      score: verdict.score,
      passing: verdict.passing,
      reasoning: verdict.reasoning,
      createdAt,
    })
    .onConflictDoUpdate({
      target: [scorerResults.scorerId, scorerResults.runId],
      set: {
        classification: verdict.classification,
        score: verdict.score,
        passing: verdict.passing,
        reasoning: verdict.reasoning,
        createdAt,
      },
    })
    .run();
  // On conflict SQLite keeps the original row id, so the id generated above is
  // not necessarily the persisted one. Every caller must use this row.
  const persisted = resultForPair(tx, scorer.id, run.id);
  if (!persisted) throw new Error('scorer result disappeared during upsert');
  return toResultDto(persisted);
}

/**
 * Automatic sampling after a terminal run.
 *
 * This is the second derived-projection exempted from per-value audit rows:
 * every result is computed from the run's audited artifacts, and the sampling
 * operation is recorded once. Benchmark trials return early so only the
 * benchmark's selected scorers can grade them.
 */
export async function maybeSample(
  db: Db,
  run: RunDto,
  config: ScorerJudgeConfig = DETERMINISTIC_ONLY,
): Promise<ScorerResultDto[]> {
  if (!isTerminalRunStatus(run.status)) return [];
  if (isBenchmarkRun(run)) return [];

  const rows = db.select().from(scorers).where(eq(scorers.factoryId, run.factoryId)).all();
  if (rows.length === 0) return [];

  const agentName = agentNameForRun(db, run);
  const artifacts = listArtifactsForRun(db, run.id);
  const createdAt = new Date().toISOString();
  // First transaction: decide what to score and collect everything the judge
  // needs. No provider call may happen while this is open (design D7).
  const { slots, pending } = db.transaction((tx) => {
    // Slots keep the result order identical to the scorer-row order even though
    // the verdicts are computed between the two transactions.
    const slots: Array<ScorerResultDto | null> = [];
    const pending: Array<{ index: number; scorer: ScorerDto }> = [];
    for (const row of rows) {
      let scorerUid = row.uid;
      try {
        const scorer = toScorerDto(row);
        scorerUid = scorer.uid;
        if (
          !scorer.enabled ||
          !scorerAppliesToAgent(scorer, agentName) ||
          !shouldSample(scorer.id, run.id, scorer.samplingRate)
        ) {
          continue;
        }
        // Re-observing the same terminal run is not a new sampling event. Reuse
        // the persisted row so the id and createdAt stay stable and no second
        // projection audit row is written.
        const existing = resultForPair(tx, scorer.id, run.id);
        if (existing) {
          slots.push(toResultDto(existing));
          continue;
        }
        slots.push(null);
        pending.push({ index: slots.length - 1, scorer });
      } catch (error) {
        // One malformed scorer must not stop the others.
        console.error(`[scorers] automatic sampling failed for ${scorerUid}:`, error);
      }
    }
    return { slots, pending };
  });

  const verdicts: Array<{ index: number; scorer: ScorerDto; verdict: ScorerVerdict }> = [];
  for (const item of pending) {
    try {
      // Only the live branch suspends; with live mode off the whole sampling
      // pass stays synchronous and demo ordering is unchanged.
      const verdict = scorerUsesLiveJudge(item.scorer, config)
        ? await judgeLive({
            scorer: item.scorer,
            run,
            artifacts,
            secrets: judgeSecrets(config),
            config,
          })
        : judge(item.scorer, run, artifacts);
      assertScorerVerdict(item.scorer, verdict);
      verdicts.push({ index: item.index, scorer: item.scorer, verdict });
    } catch (error) {
      // A bad judge must not destroy a completed run: no result row, and the
      // redacted reason goes to the same log the deterministic failure uses.
      console.error(
        `[scorers] automatic sampling failed for ${item.scorer.uid}:`,
        scorerUsesLiveJudge(item.scorer, config)
          ? scoringFailure(error, judgeSecrets(config))
          : error,
      );
    }
  }

  if (verdicts.length === 0) {
    return slots.filter((slot): slot is ScorerResultDto => slot !== null);
  }

  // Second short transaction: persist the verdicts now that every provider call
  // has finished.
  const insertedIds: string[] = [];
  db.transaction((tx) => {
    for (const item of verdicts) {
      try {
        const existing = resultForPair(tx, item.scorer.id, run.id);
        if (existing) {
          slots[item.index] = toResultDto(existing);
          continue;
        }
        const inserted = upsertResult(tx, item.scorer, run, item.verdict, createdAt);
        slots[item.index] = inserted;
        insertedIds.push(inserted.scorerId);
      } catch (error) {
        // One malformed scorer must not stop the others, and sampling must never
        // leave a partial projection.
        console.error(`[scorers] automatic sampling failed for ${item.scorer.uid}:`, error);
      }
    }
    if (insertedIds.length > 0) {
      writeAudit(tx, {
        actorUserId: null,
        action: 'scorer.results_sampled',
        subjectType: 'scorer_results',
        subjectId: run.id,
        detail: {
          projection: 'scorer_results',
          trigger: 'run_finished',
          runUid: run.uid,
          scorerIds: insertedIds,
        },
      });
    }
  });
  return slots.filter((slot): slot is ScorerResultDto => slot !== null);
}

function assertBenchmarkDispatchAllowed(db: Db, scorer: ScorerDto, run: RunDto): void {
  if (!isBenchmarkRun(run)) return;
  const trial = db.select().from(benchmarkTrials).where(eq(benchmarkTrials.runId, run.id)).get();
  if (!trial) {
    throw new AppError(
      'conflict',
      'Benchmark trial run is not linked to a benchmark run; on-demand dispatch is unavailable',
      409,
    );
  }
  const benchmark = db
    .select()
    .from(benchmarkRuns)
    .where(eq(benchmarkRuns.id, trial.benchmarkRunId))
    .get();
  const selected = benchmark ? parseJson<string[]>(benchmark.scorerIds, []) : [];
  if (!selected.includes(scorer.id)) {
    throw new AppError(
      'conflict',
      'This scorer was not selected for the benchmark run, so on-demand dispatch is unavailable',
      409,
    );
  }
}

interface PreparedDispatch {
  scorer: ScorerDto;
  run: RunDto;
  artifacts: ArtifactDto[];
}

function prepareDispatch(db: Db, scorerId: string, runId: string): PreparedDispatch {
  const scorer = getScorerById(db, scorerId);
  if (!scorer) throw new AppError('resource_not_found', 'Scorer not found', 404);
  const run = db.select().from(runsTable).where(eq(runsTable.id, runId)).get();
  if (!run) throw new AppError('resource_not_found', 'Run not found', 404);
  if (run.factoryId !== scorer.factoryId) {
    throw new AppError('resource_not_found', 'Scorer not found', 404);
  }
  const runDto = getRun(db, run.id);
  if (!runDto) throw new AppError('resource_not_found', 'Run not found', 404);
  if (!isTerminalRunStatus(runDto.status)) {
    throw new AppError('conflict', 'Only a terminal run can be scored', 409);
  }
  assertBenchmarkDispatchAllowed(db, scorer, runDto);
  return { scorer, run: runDto, artifacts: listArtifactsForRun(db, runDto.id) };
}

function deterministicVerdict(prepared: PreparedDispatch): ScorerVerdict {
  const verdict = judge(prepared.scorer, prepared.run, prepared.artifacts);
  assertScorerVerdict(prepared.scorer, verdict);
  return verdict;
}

function writeDispatchResult(
  db: Db,
  prepared: PreparedDispatch,
  verdict: ScorerVerdict,
  actorUserId: string | null,
): ScorerResultDto {
  const createdAt = new Date().toISOString();
  let result: ScorerResultDto | null = null;
  db.transaction((tx) => {
    result = upsertResult(tx, prepared.scorer, prepared.run, verdict, createdAt);
    writeAudit(tx, {
      actorUserId,
      action: 'scorer.dispatched',
      subjectType: 'scorer_result',
      subjectId: result.id,
      detail: {
        scorerId: prepared.scorer.id,
        runId: prepared.run.id,
        runUid: prepared.run.uid,
        classification: verdict.classification,
      },
    });
  });
  return result!;
}

/**
 * On-demand dispatch. It uses the same judge and storage as sampling and
 * replaces the prior row for the same `(scorer, run)` pair; unlike sampling it
 * is user-initiated, so it always writes its own audit row.
 */
export async function dispatchScorer(
  db: Db,
  scorerId: string,
  runId: string,
  actorUserId: string | null = null,
  config: ScorerJudgeConfig = DETERMINISTIC_ONLY,
): Promise<ScorerResultDto> {
  const prepared = prepareDispatch(db, scorerId, runId);
  if (!scorerUsesLiveJudge(prepared.scorer, config)) {
    return writeDispatchResult(db, prepared, deterministicVerdict(prepared), actorUserId);
  }
  const verdict = await judgeLive({
    scorer: prepared.scorer,
    run: prepared.run,
    artifacts: prepared.artifacts,
    secrets: judgeSecrets(config),
    config,
  });
  assertScorerVerdict(prepared.scorer, verdict);
  return writeDispatchResult(db, prepared, verdict, actorUserId);
}

/**
 * The deterministic half of `dispatchScorer`, exposed so the benchmark trial
 * handler can score synchronously while live mode is off. It is byte-for-byte
 * the pre-live path: no provider call and no config.
 */
export function dispatchScorerDeterministic(
  db: Db,
  scorerId: string,
  runId: string,
  actorUserId: string | null = null,
): ScorerResultDto {
  const prepared = prepareDispatch(db, scorerId, runId);
  return writeDispatchResult(db, prepared, deterministicVerdict(prepared), actorUserId);
}

export interface ListScorerResultsOptions {
  limit?: number;
  offset?: number;
}

export function listScorerResults(
  db: Db,
  scorerId: string,
  options: ListScorerResultsOptions = {},
): { results: ScorerResultDto[]; total: number } {
  const limit = options.limit ?? 50;
  const offset = options.offset ?? 0;
  const rows = db
    .select()
    .from(scorerResults)
    .where(eq(scorerResults.scorerId, scorerId))
    .orderBy(desc(scorerResults.createdAt), desc(scorerResults.id))
    .limit(limit)
    .offset(offset)
    .all();
  const total = db
    .select({ value: count() })
    .from(scorerResults)
    .where(eq(scorerResults.scorerId, scorerId))
    .get()?.value ?? 0;
  return { results: rows.map(toResultDto), total };
}

/** Every result recorded against one run, oldest first. */
export function listScorerResultsForRun(db: Db, runId: string): ScorerResultDto[] {
  return db
    .select()
    .from(scorerResults)
    .where(eq(scorerResults.runId, runId))
    .all()
    .map(toResultDto)
    .sort((a, b) => a.createdAt.localeCompare(b.createdAt) || a.id.localeCompare(b.id));
}

/**
 * Per-scorer metrics over its whole result history. Benchmark trial runs are
 * excluded for the same reason the dashboard excludes them: a trial measures
 * the factory rather than delivering work.
 */
export function computeScorerMetrics(db: Db, scorer: ScorerDto): ScorerMetricsDto {
  const rows = db
    .select({ result: scorerResults, runMetadata: runsTable.metadata })
    .from(scorerResults)
    .innerJoin(runsTable, eq(runsTable.id, scorerResults.runId))
    .where(eq(scorerResults.scorerId, scorer.id))
    .all()
    .filter((row) => !isBenchmarkRun({ metadata: row.runMetadata }));

  const classifications: Record<string, number> = Object.create(null) as Record<string, number>;
  for (const row of rows) {
    const value = row.result.classification;
    classifications[value] = (classifications[value] ?? 0) + 1;
  }
  const latest = [...rows].sort((a, b) =>
    b.result.createdAt.localeCompare(a.result.createdAt) || b.result.id.localeCompare(a.result.id),
  )[0];
  return {
    scorerUid: scorer.uid,
    total: rows.length,
    passing: rows.filter((row) => row.result.passing).length,
    classifications,
    medianScore: median(rows.map((row) => row.result.score)),
    latestAt: latest?.result.createdAt ?? null,
  };
}
