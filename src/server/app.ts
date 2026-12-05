import cookie from '@fastify/cookie';
import Fastify, { type FastifyInstance } from 'fastify';
import type { Db, Sqlite } from '../db/client';
import type { RuntimeConfig } from '../shared/config';
import { registerOpenApi } from './openapi';
import { registerAuth } from './plugins/auth';
import { registerErrorHandling } from './plugins/errors';
import { registerSecurity } from './plugins/security';
import { createApiKeyRoutes } from './routes/api-keys';
import { createAuthRoutes } from './routes/auth';
import { createAutomationRoutes } from './routes/automations';
import { createDefinitionRoutes } from './routes/definitions';
import { createFactoryConfigRoutes } from './routes/factory-config';
import { createFactoryRoutes } from './routes/factories';
import { createV1AgentRoutes } from './routes/v1/agent';
import { createV1FactoryRoutes } from './routes/v1/factory';
import { createV1InboxRoutes } from './routes/v1/inbox';
import { createV1MeasurementRoutes } from './routes/v1/measurement';
import { createV1ScheduleRoutes } from './routes/v1/schedules';
import { createV1TaskRoutes } from './routes/v1/tasks';
import { createV1McpRoutes } from '../mcp/transport-http';
import { createHealthRoutes } from './routes/health';
import { createMcpRoutes } from './routes/mcp';
import { createSecretRoutes } from './routes/secrets';
import { createAttentionRoutes } from './routes/attention';
import { createBenchmarkRoutes } from './routes/benchmarks';
import { createMetricsRoutes } from './routes/metrics';
import { createRunRoutes } from './routes/runs';
import { createScorerRoutes } from './routes/scorers';
import { createSelfImprovementRoutes } from './routes/self-improvement';
import { createScheduleRoutes } from './routes/schedules';
import { createWebhookEndpointRoutes } from './routes/webhooks';
import { createWorkItemRoutes } from './routes/work-items';
import { createEventRoutes } from './routes/events';
import { createWebhookIngressRoutes } from './routes/intake-webhooks';
import { EventBus } from './events';
import { registerStatic } from './static';
import { deriveKey } from '../core/crypto';
import { handleTrialRunFinished } from '../core/benchmarks';
import { isBenchmarkRun } from '../core/metrics';
import { upsertDailyMetricsForDays } from '../core/metrics-cache';
import { maybeSample } from '../core/scorers';
import { generateProposals } from '../core/self-improvement';
import { onRunFinished } from '../core/runs';
import { buildWorkerDeps } from '../core/orchestrator/worker';

export interface AppDeps {
  db: Db;
  sqlite: Sqlite;
  config: RuntimeConfig;
  /**
   * Directory holding the built SPA. When it is set and holds a build, the app
   * serves the app shell and falls back to it for unknown page routes.
   */
  webRoot?: string;
  /**
   * Root directory of the on-disk definition mirror. When it is set, an applied
   * definition is mirrored to `<definitionsDir>/<factoryUid>/` after commit.
   */
  definitionsDir?: string;
  /** Shared domain event bus; a fresh one is created when omitted. */
  events?: EventBus;
}

/**
 * `/webhooks/w/:uid/:token` carries a bearer secret in the path. Everything
 * else is logged unchanged so URLs stay useful for debugging.
 */
export function redactUrlToken(url: string): string {
  return url.replace(/^(\/webhooks\/w\/[^/?]+)\/[^/?]+/, '$1/[redacted]');
}

export async function buildApp(deps: AppDeps): Promise<FastifyInstance> {
  const app = Fastify({
    logger:
      deps.config.env === 'test'
        ? false
        : {
            serializers: {
              // `url_token` auth puts the secret in the path, and Pino's default
              // request serializer logs `req.url` verbatim, so the token would
              // reach the logs. Mask that one segment and leave the rest alone.
              req: (request) => ({
                method: request.method,
                url: redactUrlToken(request.url),
                remoteAddress: request.ip,
              }),
            },
          },
    // The client address drives the login rate limit, so a client-supplied
    // `X-Forwarded-For` header is only trusted when the deployment says so.
    trustProxy: deps.config.trustProxy,
  });

  const events = deps.events ?? new EventBus();
  app.decorate('domainEvents', events);

  // The same dispatcher the worker and the work-item routes use, so an intake
  // path can never queue a run the worker would have refused.
  const workerDeps = buildWorkerDeps({ db: deps.db, events, config: deps.config });

  await app.register(cookie, { secret: deps.config.sessionSecret });
  registerErrorHandling(app);
  registerSecurity(app, deps.config.appUrl);
  registerAuth(app, deps.db);

  await app.register(createHealthRoutes({ sqlite: deps.sqlite, config: deps.config }));
  await app.register(createAuthRoutes(deps));
  await app.register(createApiKeyRoutes(deps));
  await app.register(createFactoryRoutes(deps));
  await app.register(
    createV1FactoryRoutes({ db: deps.db, events, config: deps.config }),
  );
  await app.register(
    createV1TaskRoutes({ db: deps.db, events, config: deps.config }),
  );
  await app.register(
    createV1AgentRoutes({ db: deps.db, events, config: deps.config }),
  );
  await app.register(createV1MeasurementRoutes({ db: deps.db, config: deps.config }));
  await app.register(createV1InboxRoutes({ db: deps.db, events }));
  await app.register(createV1ScheduleRoutes({ db: deps.db }));
  await app.register(
    createV1McpRoutes({ db: deps.db, events, config: deps.config }),
  );
  await app.register(createFactoryConfigRoutes({ db: deps.db, config: deps.config }));
  await app.register(createSecretRoutes({ db: deps.db, config: deps.config }));
  await app.register(createMcpRoutes({ db: deps.db }));
  await app.register(createWorkItemRoutes({ db: deps.db, events, config: deps.config }));
  await app.register(createRunRoutes({ db: deps.db, events }));
  await app.register(createMetricsRoutes({ db: deps.db }));
  await app.register(createScorerRoutes({ db: deps.db, config: deps.config }));
  await app.register(createBenchmarkRoutes({ db: deps.db, events }));
  await app.register(
    createSelfImprovementRoutes({ db: deps.db, dataDir: deps.config.dataDir }),
  );
  await app.register(createAttentionRoutes({ db: deps.db, events }));
  await app.register(createAutomationRoutes({ db: deps.db }));
  await app.register(createScheduleRoutes({ db: deps.db }));
  await app.register(createWebhookEndpointRoutes({ db: deps.db }));
  await app.register(createEventRoutes({ db: deps.db, events }));
  await app.register(
    createWebhookIngressRoutes({
      db: deps.db,
      dataDir: deps.config.dataDir,
      secretKey: deriveKey(deps.config.secretKey),
      // A matched webhook starts its TRIAGE run immediately, the same way the
      // manual route does, instead of waiting for someone to press start.
      worker: workerDeps,
    }),
  );
  await app.register(
    createDefinitionRoutes({
      db: deps.db,
      config: deps.config,
      definitionsDir: deps.definitionsDir,
    }),
  );
  // The document and the Scalar page. Registered after the routes it describes
  // so a reader of this file sees the surface first, and before the SPA
  // fallback so `/api/docs` is never answered with the app shell.
  await registerOpenApi(app);

  // Registered here rather than inside `finishRun` so the run lifecycle has no
  // import cycle into the metrics cache, and a cache failure cannot fail a run:
  // `onRunFinished` catches and logs listener errors. Detach on close so apps
  // built repeatedly in one process (tests) do not accumulate listeners.
  const detachMetricsCache = onRunFinished((run) => {
    const dates = new Set([run.queuedAt.slice(0, 10)]);
    if (run.finishedAt) dates.add(run.finishedAt.slice(0, 10));
    upsertDailyMetricsForDays(deps.db, run.factoryId, [...dates], { trigger: 'run_finished' });
  });
  // Automatic scorer sampling is another independent post-commit projection. It
  // runs only after the terminal run is durable, and `onRunFinished` swallows a
  // listener exception so a judge problem can never fail a completed run.
  const detachScorerSampling = onRunFinished((run) => {
    void maybeSample(deps.db, run, deps.config).catch((error: unknown) => {
      console.error('[scorers] automatic sampling failed:', error);
    });
  });
  // A finished benchmark trial scores its run with the benchmark's own scorers
  // and starts the next trial. Like the other listeners it is post-commit, so a
  // benchmark problem can never fail a completed run.
  const detachBenchmarkTrials = onRunFinished((run) => {
    void handleTrialRunFinished(deps.db, events, run, deps.config).catch((error: unknown) => {
      console.error('[benchmarks] trial scoring failed:', error);
    });
  });
  // Self-improvement runs after sampling and benchmark scoring so every new
  // failing result is visible in the same post-commit pass. `generateProposals`
  // still applies the factory threshold and creates nothing when no group is
  // eligible.
  //
  // A benchmark trial is a measurement sample, not delivery work: letting it
  // generate proposals would open PRs and move headline metrics, which is
  // exactly what a trial must never do.
  const detachSelfImprovement = onRunFinished((run) => {
    if (isBenchmarkRun(run)) return;
    generateProposals(deps.db, events, run.factoryId, {
      dataDir: deps.config.dataDir,
      logger: app.log,
    });
  });
  app.addHook('onClose', async () => {
    detachMetricsCache();
    detachScorerSampling();
    detachBenchmarkTrials();
    detachSelfImprovement();
  });

  if (deps.webRoot) await registerStatic(app, deps.webRoot);

  return app;
}
