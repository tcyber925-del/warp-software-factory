import { eq } from 'drizzle-orm';
import type { FastifyInstance } from 'fastify';
import { z } from 'zod';
import {
  computeMetrics,
  loadMetricsInputs,
  median,
} from '../../../core/metrics';
import { addDays, DAY_MS } from '../../../core/metrics-cache';
import { getRun, getRunByUid } from '../../../core/runs';
import {
  dispatchScorer,
  findScorerByUid,
  listScorerResultsForRun,
  listScorers,
  type ScorerJudgeConfig,
} from '../../../core/scorers';
import type { Db } from '../../../db/client';
import { factories } from '../../../db/schema';
import { AppError } from '../../../shared/errors';
import type { ScorerDto } from '../../../shared/types';
import { afterCursor, compareDesc, listResponse, parseListQuery } from './envelope';

const MetricsQuery = z.object({
  from: z.string().optional(),
  to: z.string().optional(),
});

const DispatchBody = z.object({ run_uid: z.string().min(1) });

const DEFAULT_RANGE_DAYS = 30;
const MAX_RANGE_DAYS = 3660;

/**
 * Scorers have no `created_at` column, so the shared `(createdAt, id)` cursor
 * cannot carry a real position. The envelope cursor stores this fixed
 * timestamp; the ordering that actually advances the page is the prefixed
 * ULID `id` (creation order for rows the app creates). If a `created_at`
 * column is ever added to `scorers`, replace this constant with that column.
 */
const SCORER_CURSOR_TIMESTAMP = '1970-01-01T00:00:00.000Z';

interface Range {
  from: string;
  to: string;
}

interface PrCostRow {
  prUid: string;
  number: number;
  title: string;
  costCents: number;
  linesChanged: number;
}

const SIZE_BANDS = [
  { size: 'small', minLines: 0, maxLines: 50 },
  { size: 'medium', minLines: 50, maxLines: 250 },
  { size: 'large', minLines: 250, maxLines: 1000 },
  { size: 'xlarge', minLines: 1000, maxLines: Number.POSITIVE_INFINITY },
] as const;

function utcToday(): string {
  return new Date().toISOString().slice(0, 10);
}

function daysBetween(from: string, to: string): number {
  const start = Date.parse(`${from}T00:00:00.000Z`);
  const end = Date.parse(`${to}T00:00:00.000Z`);
  return Math.floor((end - start) / DAY_MS);
}

/** Accepts `YYYY-MM-DD` or an ISO timestamp and returns its UTC date. */
function parseDateOnly(value: string, field: string): string {
  const date = value.slice(0, 10);
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) {
    throw new AppError('invalid_request', `\`${field}\` must be an ISO date`, 400);
  }
  const parsed = new Date(`${date}T00:00:00.000Z`);
  if (Number.isNaN(parsed.getTime()) || parsed.toISOString().slice(0, 10) !== date) {
    throw new AppError('invalid_request', `\`${field}\` must be an ISO date`, 400);
  }
  return date;
}

/**
 * The same trailing window `/api/app/factories/:uid/metrics` uses: 30 days
 * ending today unless `from`/`to` narrow it.
 */
function parseRange(query: unknown): Range {
  const parsed = MetricsQuery.parse(query);
  const toValue = parsed.to?.trim();
  const to = toValue ? parseDateOnly(toValue, 'to') : utcToday();
  const fromValue = parsed.from?.trim();
  const from = fromValue
    ? parseDateOnly(fromValue, 'from')
    : addDays(to, -(DEFAULT_RANGE_DAYS - 1));
  if (from > to) {
    throw new AppError('invalid_request', '`from` must not be after `to`', 400);
  }
  if (daysBetween(from, to) + 1 > MAX_RANGE_DAYS) {
    throw new AppError(
      'invalid_request',
      `Metrics range cannot exceed ${MAX_RANGE_DAYS} days`,
      400,
    );
  }
  return { from, to };
}

/**
 * Per-PR cost attribution for the PRs opened in the range, read from the same
 * `loadMetricsInputs` projection `computeMetrics` uses. No cost is re-derived.
 */
function openedPrCosts(db: Db, factoryId: string, range: Range): PrCostRow[] {
  const inputs = loadMetricsInputs(db, factoryId);
  const lower = `${range.from}T00:00:00.000Z`;
  const upper = `${range.to}T23:59:59.999Z`;
  return inputs.countedPrs
    .filter((pr) => pr.createdAt >= lower && pr.createdAt <= upper)
    .map((pr) => ({
      prUid: pr.uid,
      number: pr.number,
      title: pr.title,
      costCents: inputs.costByPrUid.get(pr.uid) ?? 0,
      linesChanged: pr.additions + pr.deletions,
    }));
}

function byCostDesc(a: PrCostRow, b: PrCostRow): number {
  return (
    b.costCents - a.costCents ||
    a.number - b.number ||
    a.prUid.localeCompare(b.prUid)
  );
}

export function createV1MeasurementRoutes(deps: { db: Db; config: ScorerJudgeConfig }) {
  const { db, config } = deps;

  return async function v1MeasurementRoutes(app: FastifyInstance): Promise<void> {
    app.get<{ Params: { uid: string } }>(
      '/api/v1/factory/:uid/metrics',
      { preHandler: app.authenticate },
      async (request) => {
        const { factory } = await app.authorizeFactory(request, request.params.uid, 'VIEWER');
        const range = parseRange(request.query);
        return computeMetrics(db, { factoryId: factory.id, ...range });
      },
    );

    app.get<{ Params: { uid: string } }>(
      '/api/v1/factory/:uid/costs/per-pr',
      { preHandler: app.authenticate },
      async (request) => {
        const { factory } = await app.authorizeFactory(request, request.params.uid, 'VIEWER');
        const range = parseRange(request.query);
        const metrics = computeMetrics(db, { factoryId: factory.id, ...range });
        return {
          factory_uid: factory.uid,
          range,
          cost_per_pr_cents: metrics.costPerPr,
          prs_opened: metrics.prsOpened,
        };
      },
    );

    app.get<{ Params: { uid: string } }>(
      '/api/v1/factory/:uid/costs/per-pr/top',
      { preHandler: app.authenticate },
      async (request) => {
        const { factory } = await app.authorizeFactory(request, request.params.uid, 'VIEWER');
        const range = parseRange(request.query);
        const metrics = computeMetrics(db, { factoryId: factory.id, ...range });
        const data = metrics.mostExpensivePrs.map((pr) => ({
          pr_uid: pr.uid,
          number: pr.number,
          title: pr.title,
          cost_cents: pr.costCents,
        }));
        return { factory_uid: factory.uid, range, data };
      },
    );

    app.get<{ Params: { uid: string } }>(
      '/api/v1/factory/:uid/costs/per-pr/by-size',
      { preHandler: app.authenticate },
      async (request) => {
        const { factory } = await app.authorizeFactory(request, request.params.uid, 'VIEWER');
        const range = parseRange(request.query);
        const prs = openedPrCosts(db, factory.id, range);
        const data = SIZE_BANDS.map((band) => {
          const inBand = prs.filter(
            (pr) => pr.linesChanged >= band.minLines && pr.linesChanged < band.maxLines,
          );
          return {
            size: band.size,
            prs: inBand.length,
            cost_per_pr_cents: median(inBand.map((pr) => pr.costCents)),
          };
        });
        return { factory_uid: factory.uid, range, data };
      },
    );

    app.get<{ Params: { uid: string } }>(
      '/api/v1/factory/:uid/costs/breakdown',
      { preHandler: app.authenticate },
      async (request) => {
        const { factory } = await app.authorizeFactory(request, request.params.uid, 'VIEWER');
        const range = parseRange(request.query);
        const rows = openedPrCosts(db, factory.id, range).sort(byCostDesc);
        const data = rows.map((row) => ({
          pr_uid: row.prUid,
          number: row.number,
          title: row.title,
          cost_cents: row.costCents,
        }));
        return {
          factory_uid: factory.uid,
          range,
          total_cost_cents: data.reduce((total, row) => total + row.cost_cents, 0),
          data,
        };
      },
    );

    app.get<{ Params: { uid: string } }>(
      '/api/v1/factory/:uid/scorers',
      { preHandler: app.authenticate },
      async (request) => {
        const { factory } = await app.authorizeFactory(request, request.params.uid, 'VIEWER');
        const { limit, cursor } = parseListQuery(request.query);
        const rows = listScorers(db, factory.id)
          .map((scorer: ScorerDto) => ({
            createdAt: SCORER_CURSOR_TIMESTAMP,
            id: scorer.id,
            scorer,
          }))
          .sort(compareDesc);
        const page = listResponse(afterCursor(rows, cursor).slice(0, limit + 1), limit);
        return {
          data: page.data.map((entry) => entry.scorer),
          next_cursor: page.next_cursor,
        };
      },
    );

    app.post<{ Params: { factoryUid: string; scorerUid: string } }>(
      '/api/v1/factory/:factoryUid/scorers/:scorerUid/dispatch',
      { preHandler: app.authenticate },
      async (request) => {
        // Dispatch is `FACTORY_USER` here because `/api/app` guards the same
        // operation that way; a stricter v1 role would refuse a user the app
        // allows.
        const { factory } = await app.authorizeFactory(
          request,
          request.params.factoryUid,
          'FACTORY_USER',
        );
        const scorer = findScorerByUid(db, factory.id, request.params.scorerUid);
        if (!scorer) throw new AppError('resource_not_found', 'Scorer not found', 404);
        const body = DispatchBody.parse(request.body);
        const run = getRunByUid(db, body.run_uid);
        if (!run || run.factoryId !== factory.id) {
          throw new AppError('resource_not_found', 'Run not found', 404);
        }
        return {
          result: await dispatchScorer(db, scorer.id, run.id, request.auth?.id ?? null, config),
        };
      },
    );

    app.get<{ Params: { runId: string } }>(
      '/api/v1/factory/runs/:runId/scores',
      { preHandler: app.authenticate },
      async (request) => {
        const run =
          getRunByUid(db, request.params.runId) ?? getRun(db, request.params.runId);
        if (!run) throw new AppError('resource_not_found', 'Run not found', 404);
        const factory = db
          .select()
          .from(factories)
          .where(eq(factories.id, run.factoryId))
          .get();
        if (!factory) throw new AppError('resource_not_found', 'Run not found', 404);
        // A run in a factory the caller cannot see must look missing, not
        // forbidden, so `authorizeFactory` supplies the 404.
        await app.authorizeFactory(request, factory.uid, 'VIEWER');
        return { data: listScorerResultsForRun(db, run.id) };
      },
    );
  };
}
