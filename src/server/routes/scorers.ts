import type { FastifyInstance } from 'fastify';
import { z } from 'zod';
import { getRunByUid } from '../../core/runs';
import {
  computeScorerMetrics,
  createScorer,
  deleteScorer,
  dispatchScorer,
  findScorerByUid,
  listScorerResults,
  listScorers,
  updateScorer,
  type ScorerJudgeConfig,
} from '../../core/scorers';
import type { Db } from '../../db/client';
import { AppError } from '../../shared/errors';

const LabelBody = z.object({
  value: z.string().trim().min(1).max(120),
  description: z.string().max(2000).optional(),
  score: z.number().min(0).max(1),
});

const CreateBody = z.object({
  name: z.string().trim().min(1).max(120),
  description: z.string().max(2000).optional(),
  agentNames: z.array(z.string().trim().min(1).max(120)).max(100).optional(),
  labels: z.array(LabelBody).min(1).max(20),
  passingScore: z.number().min(0).max(1),
  samplingRate: z.number().int().min(0).max(100).optional(),
  model: z.string().trim().min(1).max(120).nullable().optional(),
  selfImprovement: z.boolean().optional(),
  instructions: z.string().max(20_000).optional(),
  enabled: z.boolean().optional(),
});

const UpdateBody = CreateBody.partial();

const DispatchFromScorerBody = z.object({ runUid: z.string().min(1) });
const DispatchFromRunBody = z.object({ scorerUid: z.string().min(1) });

const ResultsQuery = z.object({
  limit: z.coerce.number().int().min(1).max(200).optional(),
  offset: z.coerce.number().int().min(0).optional(),
});

export function createScorerRoutes(deps: { db: Db; config: ScorerJudgeConfig }) {
  const { db, config } = deps;

  return async function scorerRoutes(app: FastifyInstance): Promise<void> {
    const scorerOr404 = (factoryId: string, uid: string) => {
      const scorer = findScorerByUid(db, factoryId, uid);
      if (!scorer) throw new AppError('resource_not_found', 'Scorer not found', 404);
      return scorer;
    };

    app.get<{ Params: { uid: string } }>(
      '/api/app/factories/:uid/scorers',
      { preHandler: app.authenticate },
      async (request) => {
        const { factory } = await app.authorizeFactory(request, request.params.uid, 'VIEWER');
        return { scorers: listScorers(db, factory.id) };
      },
    );

    app.post<{ Params: { uid: string } }>(
      '/api/app/factories/:uid/scorers',
      { preHandler: app.authenticate },
      async (request, reply) => {
        const { factory } = await app.authorizeFactory(request, request.params.uid, 'FACTORY_USER');
        const body = CreateBody.parse(request.body);
        const scorer = createScorer(db, {
          factoryId: factory.id,
          actorUserId: request.auth?.id ?? null,
          ...body,
        });
        reply.code(201);
        return { scorer };
      },
    );

    app.get<{ Params: { uid: string; scorerUid: string } }>(
      '/api/app/factories/:uid/scorers/:scorerUid',
      { preHandler: app.authenticate },
      async (request) => {
        const { factory } = await app.authorizeFactory(request, request.params.uid, 'VIEWER');
        return { scorer: scorerOr404(factory.id, request.params.scorerUid) };
      },
    );

    app.patch<{ Params: { uid: string; scorerUid: string } }>(
      '/api/app/factories/:uid/scorers/:scorerUid',
      { preHandler: app.authenticate },
      async (request) => {
        const { factory } = await app.authorizeFactory(request, request.params.uid, 'FACTORY_USER');
        const existing = scorerOr404(factory.id, request.params.scorerUid);
        const body = UpdateBody.parse(request.body);
        const scorer = updateScorer(db, existing.id, {
          ...body,
          actorUserId: request.auth?.id ?? null,
        });
        return { scorer };
      },
    );

    app.delete<{ Params: { uid: string; scorerUid: string } }>(
      '/api/app/factories/:uid/scorers/:scorerUid',
      { preHandler: app.authenticate },
      async (request, reply) => {
        const { factory } = await app.authorizeFactory(request, request.params.uid, 'FACTORY_USER');
        const existing = scorerOr404(factory.id, request.params.scorerUid);
        deleteScorer(db, existing.id, request.auth?.id ?? null);
        reply.code(204);
        return null;
      },
    );

    app.get<{ Params: { uid: string; scorerUid: string } }>(
      '/api/app/factories/:uid/scorers/:scorerUid/results',
      { preHandler: app.authenticate },
      async (request) => {
        const { factory } = await app.authorizeFactory(request, request.params.uid, 'VIEWER');
        const scorer = scorerOr404(factory.id, request.params.scorerUid);
        const query = ResultsQuery.parse(request.query);
        const { results, total } = listScorerResults(db, scorer.id, {
          limit: query.limit,
          offset: query.offset,
        });
        return { results, total, limit: query.limit ?? 50, offset: query.offset ?? 0 };
      },
    );

    app.get<{ Params: { uid: string; scorerUid: string } }>(
      '/api/app/factories/:uid/scorers/:scorerUid/metrics',
      { preHandler: app.authenticate },
      async (request) => {
        const { factory } = await app.authorizeFactory(request, request.params.uid, 'VIEWER');
        const scorer = scorerOr404(factory.id, request.params.scorerUid);
        return { metrics: computeScorerMetrics(db, scorer) };
      },
    );

    app.post<{ Params: { uid: string; scorerUid: string } }>(
      '/api/app/factories/:uid/scorers/:scorerUid/dispatch',
      { preHandler: app.authenticate },
      async (request) => {
        const { factory } = await app.authorizeFactory(request, request.params.uid, 'FACTORY_USER');
        const scorer = scorerOr404(factory.id, request.params.scorerUid);
        const body = DispatchFromScorerBody.parse(request.body);
        const run = getRunByUid(db, body.runUid);
        if (!run || run.factoryId !== factory.id) {
          throw new AppError('resource_not_found', 'Run not found', 404);
        }
        return {
          result: await dispatchScorer(db, scorer.id, run.id, request.auth?.id ?? null, config),
        };
      },
    );

    app.post<{ Params: { uid: string; runUid: string } }>(
      '/api/app/factories/:uid/runs/:runUid/scorer_dispatch',
      { preHandler: app.authenticate },
      async (request) => {
        const { factory } = await app.authorizeFactory(request, request.params.uid, 'FACTORY_USER');
        const body = DispatchFromRunBody.parse(request.body);
        const scorer = scorerOr404(factory.id, body.scorerUid);
        const run = getRunByUid(db, request.params.runUid);
        if (!run || run.factoryId !== factory.id) {
          throw new AppError('resource_not_found', 'Run not found', 404);
        }
        return {
          result: await dispatchScorer(db, scorer.id, run.id, request.auth?.id ?? null, config),
        };
      },
    );
  };
}
