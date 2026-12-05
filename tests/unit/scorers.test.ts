import { randomUUID } from 'node:crypto';
import { eq } from 'drizzle-orm';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  computeScorerMetrics,
  createScorer,
  deleteScorer,
  dispatchScorer,
  listScorerResults,
  maybeSample,
  samplingBucket,
  shouldSample,
  updateScorer,
  validateScorerLabels,
} from '../../src/core/scorers';
import { getRun } from '../../src/core/runs';
import { createDb } from '../../src/db/client';
import { migrate } from '../../src/db/migrate';
import { auditLog } from '../../src/db/schema';
import type { ScorerDto } from '../../src/shared/types';

const START = '2026-01-01T00:00:00.000Z';

function fixture() {
  const { sqlite, db } = createDb(':memory:');
  migrate(sqlite);
  sqlite.exec(`
    insert into teams (id,name,slug,created_at) values ('team_demo','Acme','acme','${START}');
    insert into users (id,name,email,password_hash,avatar_color,created_at)
      values ('usr_1','Ada','ada@acme.dev','x','#000','${START}');
    insert into factories (id,uid,team_id,name,alias,created_at,updated_at) values
      ('fac_1','factory-1','team_demo','Payments','payments','${START}','${START}');
    insert into agents (id,uid,factory_id,name,display_name,agent_type,created_at,updated_at) values
      ('agt_impl','${randomUUID()}','fac_1','implementer','Implementer','IMPLEMENT','${START}','${START}'),
      ('agt_rev','${randomUUID()}','fac_1','reviewer','Reviewer','REVIEW','${START}','${START}');
    insert into work_items (id,uid,factory_id,title,prompt,created_at,updated_at)
      values ('wi_1','${randomUUID()}','fac_1','Work','Do the work','${START}','${START}');
  `);

  function addRun(input: {
    id: string;
    status?: string;
    agentId?: string;
    metadata?: string;
    queuedAt?: string;
  }): string {
    const queuedAt = input.queuedAt ?? START;
    sqlite
      .prepare(
        `insert into runs (id,uid,factory_id,work_item_id,agent_id,title,prompt,stage,status,
           source,harness,model,cost_cents,queued_at,finished_at,created_at,updated_at,metadata)
         values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`,
      )
      .run(
        input.id,
        randomUUID(),
        'fac_1',
        'wi_1',
        input.agentId ?? 'agt_impl',
        input.id,
        input.id,
        'IMPLEMENT',
        input.status ?? 'SUCCEEDED',
        'MANUAL',
        'demo',
        'gpt-5',
        10,
        queuedAt,
        queuedAt,
        queuedAt,
        queuedAt,
        input.metadata ?? '{}',
      );
    return getRun(db, input.id)!.id;
  }

  function addArtifact(runId: string, kind: string, name: string, content: string): void {
    sqlite
      .prepare(
        `insert into artifacts (id,uid,run_id,work_item_id,kind,name,content,mime,sha256,created_at)
         values (?,?,?,?,?,?,?,?,?,?)`,
      )
      .run(`art_${randomUUID()}`, randomUUID(), runId, 'wi_1', kind, name, content, 'text/plain', '0'.repeat(64), START);
  }

  return { sqlite, db, addRun, addArtifact };
}

const LABELS = [
  { value: 'poor', description: '', score: 0 },
  { value: 'fair', description: '', score: 0.5 },
  { value: 'good', description: '', score: 0.75 },
  { value: 'excellent', description: '', score: 1 },
];

function baseScorer(overrides: Partial<Parameters<typeof createScorer>[1]> = {}) {
  return {
    factoryId: 'fac_1',
    name: `Quality ${randomUUID()}`,
    labels: LABELS,
    passingScore: 0.5,
    samplingRate: 100,
    agentNames: ['implementer'],
    ...overrides,
  };
}

function makeScorer(db: ReturnType<typeof fixture>['db'], overrides: Partial<Parameters<typeof createScorer>[1]> = {}): ScorerDto {
  return createScorer(db, baseScorer(overrides));
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe('scorer label validation', () => {
  it('rejects empty and oversized label sets', () => {
    expect(() => validateScorerLabels([], 0.5)).toThrow(/at least one label/);
    const many = Array.from({ length: 21 }, (_, index) => ({ value: `l${index}`, description: '', score: index / 20 }));
    expect(() => validateScorerLabels(many, 0.5)).toThrow(/at most 20 labels/);
  });

  it('rejects duplicate values, out-of-range scores, and bad passing scores', () => {
    expect(() =>
      validateScorerLabels(
        [
          { value: 'same', description: '', score: 0.1 },
          { value: 'same', description: '', score: 0.9 },
        ],
        0.5,
      ),
    ).toThrow(/unique/);
    expect(() => validateScorerLabels([{ value: 'bad', description: '', score: 1.1 }], 0.5)).toThrow(
      /between 0 and 1/,
    );
    expect(() => validateScorerLabels(LABELS, 2)).toThrow(/passingScore/);
  });

  it('requires a label on each side of the passing score', () => {
    expect(() =>
      validateScorerLabels(
        [
          { value: 'low', description: '', score: 0.2 },
          { value: 'also-low', description: '', score: 0.3 },
        ],
        0.5,
      ),
    ).toThrow(/at or above passingScore/);
    expect(() =>
      validateScorerLabels(
        [
          { value: 'high', description: '', score: 0.6 },
          { value: 'higher', description: '', score: 0.9 },
        ],
        0.5,
      ),
    ).toThrow(/below passingScore/);
  });

  it('reports each violation as a 400 invalid_request', () => {
    expect(() => validateScorerLabels([], 0.5)).toThrow(
      expect.objectContaining({ statusCode: 400, code: 'invalid_request' }),
    );
  });
});

describe('scorer persistence', () => {
  it('assigns a UUID v4 uid', () => {
    const { sqlite, db } = fixture();
    const scorer = makeScorer(db);
    expect(scorer.uid).toMatch(
      /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i,
    );
    sqlite.close();
  });

  it('refuses to update or delete a definition-backed scorer', () => {
    const { sqlite, db } = fixture();
    const scorer = makeScorer(db, { sourcePath: 'scorers/quality/scorer.md' });

    expect(() => updateScorer(db, scorer.id, { description: 'changed' })).toThrow(
      expect.objectContaining({ statusCode: 409, code: 'conflict' }),
    );
    expect(() => deleteScorer(db, scorer.id)).toThrow(
      expect.objectContaining({ statusCode: 409, code: 'conflict' }),
    );
    sqlite.close();
  });
});

describe('deterministic sampling', () => {
  it('never selects at 0 and always selects at 100', () => {
    expect(shouldSample('sc_1', 'run_1', 0)).toBe(false);
    expect(shouldSample('sc_1', 'run_1', 100)).toBe(true);
  });

  it('is stable for the same pair and follows the bucket threshold', () => {
    const bucket = samplingBucket('sc_1', 'run_1');
    expect(samplingBucket('sc_1', 'run_1')).toBe(bucket);
    expect(shouldSample('sc_1', 'run_1', bucket)).toBe(false);
    expect(shouldSample('sc_1', 'run_1', bucket + 1)).toBe(true);
  });
});

describe('maybeSample', () => {
  it('creates one result for a terminal run whose agent is selected', async () => {
    const { sqlite, db, addRun } = fixture();
    const scorer = makeScorer(db);
    const runId = addRun({ id: 'run_1' });

    const results = await maybeSample(db, getRun(db, runId)!);
    expect(results).toHaveLength(1);
    expect(results[0]?.classification).toBe('poor');
    expect(listScorerResults(db, scorer.id).total).toBe(1);
    sqlite.close();
  });

  it('reuses the persisted result and writes no second audit when called again', async () => {
    const { sqlite, db, addRun } = fixture();
    const scorer = makeScorer(db);
    const runId = addRun({ id: 'run_1' });

    const first = await maybeSample(db, getRun(db, runId)!);
    const second = await maybeSample(db, getRun(db, runId)!);
    expect(first).toHaveLength(1);
    expect(second).toHaveLength(1);
    expect(second[0]?.id).toBe(first[0]?.id);
    expect(second[0]).toEqual(first[0]);

    const { results, total } = listScorerResults(db, scorer.id);
    expect(total).toBe(1);
    expect(results[0]?.id).toBe(first[0]?.id);
    const audits = db.select().from(auditLog).where(eq(auditLog.action, 'scorer.results_sampled')).all();
    expect(audits).toHaveLength(1);
    sqlite.close();
  });

  it('does nothing for an in-progress run', async () => {
    const { sqlite, db, addRun } = fixture();
    const scorer = makeScorer(db);
    const runId = addRun({ id: 'run_1', status: 'INPROGRESS' });

    expect(await maybeSample(db, getRun(db, runId)!)).toEqual([]);
    expect(listScorerResults(db, scorer.id).total).toBe(0);
    sqlite.close();
  });

  it('adds a scorer created after the first sampling pass', async () => {
    const { sqlite, db, addRun } = fixture();
    makeScorer(db, { name: 'First' });
    const runId = addRun({ id: 'run_1' });

    expect(await maybeSample(db, getRun(db, runId)!)).toHaveLength(1);
    const secondScorer = makeScorer(db, { name: 'Second' });
    const secondPass = await maybeSample(db, getRun(db, runId)!);
    expect(secondPass).toHaveLength(2);
    expect(new Set(secondPass.map((result) => result.id)).size).toBe(2);
    const audits = db.select().from(auditLog).where(eq(auditLog.action, 'scorer.results_sampled')).all();
    expect(audits).toHaveLength(2);
    expect(JSON.parse(audits[1]?.detail ?? '{}').scorerIds).toEqual([secondScorer.id]);
    sqlite.close();
  });

  it('skips a disabled scorer and a scorer whose agent list excludes the run agent', async () => {
    const { sqlite, db, addRun } = fixture();
    const disabled = makeScorer(db, { enabled: false });
    const otherAgent = makeScorer(db, { agentNames: ['reviewer'] });
    const runId = addRun({ id: 'run_1' });

    expect(await maybeSample(db, getRun(db, runId)!)).toEqual([]);
    expect(listScorerResults(db, disabled.id).total).toBe(0);
    expect(listScorerResults(db, otherAgent.id).total).toBe(0);
    sqlite.close();
  });

  it('bypasses a benchmark trial run', async () => {
    const { sqlite, db, addRun } = fixture();
    const scorer = makeScorer(db);
    const runId = addRun({ id: 'run_1', metadata: JSON.stringify({ benchmarkRunId: 'bmr_1' }) });

    expect(await maybeSample(db, getRun(db, runId)!)).toEqual([]);
    expect(listScorerResults(db, scorer.id).total).toBe(0);
    sqlite.close();
  });

  it('records the sampling projection once for every selected scorer', async () => {
    const { sqlite, db, addRun } = fixture();
    makeScorer(db, { name: 'First' });
    makeScorer(db, { name: 'Second' });
    const runId = addRun({ id: 'run_1' });

    const results = await maybeSample(db, getRun(db, runId)!);
    expect(results).toHaveLength(2);
    const audits = db.select().from(auditLog).where(eq(auditLog.action, 'scorer.results_sampled')).all();
    expect(audits).toHaveLength(1);
    expect(JSON.parse(audits[0]?.detail ?? '{}')).toMatchObject({
      projection: 'scorer_results',
      trigger: 'run_finished',
    });
    sqlite.close();
  });

  it('keeps other results when one scorer row is malformed', async () => {
    const { sqlite, db, addRun } = fixture();
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const good = makeScorer(db);
    sqlite
      .prepare(
        `insert into scorers (id,uid,factory_id,name,labels,passing_score,sampling_rate,agent_names)
         values (?,?,?,?,?,?,?,?)`,
      )
      .run('sc_bad', randomUUID(), 'fac_1', 'Broken', 'not-json', 0.5, 100, '["implementer"]');
    const runId = addRun({ id: 'run_1' });

    const results = await maybeSample(db, getRun(db, runId)!);
    expect(results).toHaveLength(1);
    expect(listScorerResults(db, good.id).total).toBe(1);
    expect(listScorerResults(db, 'sc_bad').total).toBe(0);
    expect(getRun(db, runId)?.status).toBe('SUCCEEDED');
    sqlite.close();
  });

  it('keeps sampling when another row has malformed agent_names', async () => {
    const { sqlite, db, addRun } = fixture();
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const good = makeScorer(db);
    sqlite
      .prepare(
        `insert into scorers (id,uid,factory_id,name,labels,passing_score,sampling_rate,agent_names)
         values (?,?,?,?,?,?,?,?)`,
      )
      .run(
        'sc_bad_agent',
        randomUUID(),
        'fac_1',
        'Bad agent names',
        JSON.stringify(LABELS),
        0.5,
        100,
        '{}',
      );
    const runId = addRun({ id: 'run_1' });

    const results = await maybeSample(db, getRun(db, runId)!);
    expect(results).toHaveLength(1);
    expect(listScorerResults(db, good.id).total).toBe(1);
    sqlite.close();
  });
});

describe('dispatchScorer', () => {
  it('replaces the prior sampled result for the same scorer and run', async () => {
    const { sqlite, db, addRun, addArtifact } = fixture();
    const scorer = makeScorer(db);
    const runId = addRun({ id: 'run_1' });

    const sampled = (await maybeSample(db, getRun(db, runId)!))[0];
    expect(sampled?.score).toBe(0);

    addArtifact(runId, 'TEST_OUTPUT', 'test-output.txt', '$ npm test\nAll tests passed');
    addArtifact(runId, 'DIFF', 'change.diff', 'diff --git a/src/a.ts b/src/a.ts\n+++ b/src/a.ts');

    const dispatched = await dispatchScorer(db, scorer.id, runId, 'usr_1');
    expect(dispatched.score).toBeGreaterThan(sampled?.score ?? 0);
    const { results, total } = listScorerResults(db, scorer.id);
    expect(total).toBe(1);
    expect(results[0]?.score).toBe(dispatched.score);
    sqlite.close();
  });

  it('refuses to score a non-terminal run', async () => {
    const { sqlite, db, addRun } = fixture();
    const scorer = makeScorer(db);
    const runId = addRun({ id: 'run_1', status: 'INPROGRESS' });

    await expect(dispatchScorer(db, scorer.id, runId)).rejects.toThrow(
      expect.objectContaining({ statusCode: 409 }),
    );
    sqlite.close();
  });

  it('writes an audit row for a user-initiated dispatch', async () => {
    const { sqlite, db, addRun } = fixture();
    const scorer = makeScorer(db);
    const runId = addRun({ id: 'run_1' });

    await dispatchScorer(db, scorer.id, runId, 'usr_1');
    const audits = db.select().from(auditLog).where(eq(auditLog.action, 'scorer.dispatched')).all();
    expect(audits).toHaveLength(1);
    expect(audits[0]?.actorUserId).toBe('usr_1');
    sqlite.close();
  });

  it('returns the persisted result id on repeated dispatch and audits that id', async () => {
    const { sqlite, db, addRun } = fixture();
    const scorer = makeScorer(db);
    const runId = addRun({ id: 'run_1' });

    const first = await dispatchScorer(db, scorer.id, runId, 'usr_1');
    const second = await dispatchScorer(db, scorer.id, runId, 'usr_1');
    expect(second.id).toBe(first.id);

    const { results, total } = listScorerResults(db, scorer.id);
    expect(total).toBe(1);
    expect(results[0]?.id).toBe(first.id);

    const audits = db.select().from(auditLog).where(eq(auditLog.action, 'scorer.dispatched')).all();
    expect(audits).toHaveLength(2);
    expect(audits[0]?.subjectId).toBe(first.id);
    expect(audits[1]?.subjectId).toBe(first.id);
    sqlite.close();
  });

  it('does not touch the run row', async () => {
    const { sqlite, db, addRun } = fixture();
    const scorer = makeScorer(db);
    const runId = addRun({ id: 'run_1' });

    await dispatchScorer(db, scorer.id, runId);
    expect(getRun(db, runId)?.status).toBe('SUCCEEDED');
    sqlite.close();
  });
});

describe('benchmark dispatch guard', () => {
  function benchmarkRun(sqlite: ReturnType<typeof fixture>['sqlite'], scorer: ScorerDto, runId: string) {
    sqlite.exec(`
      insert into benchmarks (id,uid,factory_id,name) values ('bm_1','${randomUUID()}','fac_1','Bench');
      insert into benchmark_tasks (id,benchmark_id,name,prompt) values ('bmt_1','bm_1','Task','Do it');
    `);
    sqlite
      .prepare('insert into benchmark_runs (id,uid,benchmark_id,scorer_ids) values (?,?,?,?)')
      .run('bmr_1', randomUUID(), 'bm_1', JSON.stringify([scorer.id]));
    sqlite
      .prepare('insert into benchmark_trials (id,benchmark_run_id,task_id,run_id) values (?,?,?,?)')
      .run('bmtl_1', 'bmr_1', 'bmt_1', runId);
  }

  it('allows a benchmark-selected scorer and rejects an unselected one', async () => {
    const { sqlite, db, addRun } = fixture();
    const selected = makeScorer(db, { name: 'Selected' });
    const other = makeScorer(db, { name: 'Not selected' });
    const runId = addRun({ id: 'run_1', metadata: JSON.stringify({ benchmarkRunId: 'bmr_1' }) });
    benchmarkRun(sqlite, selected, runId);

    expect((await dispatchScorer(db, selected.id, runId)).scorerId).toBe(selected.id);
    await expect(dispatchScorer(db, other.id, runId)).rejects.toThrow(
      expect.objectContaining({ statusCode: 409, code: 'conflict' }),
    );
    sqlite.close();
  });

  it('rejects a benchmark-marked run with no linked trial', async () => {
    const { sqlite, db, addRun } = fixture();
    const scorer = makeScorer(db);
    const runId = addRun({ id: 'run_1', metadata: JSON.stringify({ benchmarkRunId: 'bmr_missing' }) });

    await expect(dispatchScorer(db, scorer.id, runId)).rejects.toThrow(
      /not linked to a benchmark run/,
    );
    sqlite.close();
  });
});

describe('computeScorerMetrics', () => {
  it('aggregates classifications and excludes benchmark trial runs', async () => {
    const { sqlite, db, addRun } = fixture();
    const scorer = makeScorer(db);
    addRun({ id: 'run_1' });
    addRun({ id: 'run_2' });
    addRun({ id: 'run_trial', metadata: JSON.stringify({ benchmarkRunId: 'bmr_1' }) });

    await dispatchScorer(db, scorer.id, 'run_1');
    await dispatchScorer(db, scorer.id, 'run_2');
    sqlite
      .prepare(
        `insert into scorer_results (id,scorer_id,run_id,classification,score,passing,reasoning,created_at)
         values (?,?,?,?,?,?,?,?)`,
      )
      .run('sr_trial', scorer.id, 'run_trial', 'poor', 0, 0, '', START);
    const metrics = computeScorerMetrics(db, scorer);
    expect(metrics.total).toBe(2);
    expect({ ...metrics.classifications }).toEqual({ poor: 2 });
    expect(metrics.medianScore).toBe(0);
    sqlite.close();
  });

  it('keeps a label named __proto__ as an own classification key', async () => {
    const { sqlite, db, addRun } = fixture();
    const scorer = makeScorer(db, {
      labels: [
        { value: '__proto__', description: '', score: 0 },
        { value: 'good', description: '', score: 1 },
      ],
      passingScore: 0.5,
    });
    const runId = addRun({ id: 'run_1' });

    await dispatchScorer(db, scorer.id, runId);
    const metrics = computeScorerMetrics(db, scorer);
    expect(Object.prototype.hasOwnProperty.call(metrics.classifications, '__proto__')).toBe(true);
    expect(metrics.classifications['__proto__']).toBe(1);
    sqlite.close();
  });
});
