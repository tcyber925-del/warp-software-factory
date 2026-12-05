import type { Config } from '../../shared/config';
import { AppError } from '../../shared/errors';
import type { ArtifactDto, RunDto, ScorerDto } from '../../shared/types';
import { hydrateArtifacts, type ScorerVerdict } from '../scorer-judge';
import { liveRequest, readJson, redact } from './http';

const DEFAULT_BASE_URL = 'https://api.openai.com/v1';
const MAX_ARTIFACT_CHARS = 20_000;
const MAX_ERROR_BODY_CHARS = 500;

export type LiveJudgeConfig = Pick<Config, 'liveMode' | 'openaiBaseUrl' | 'openaiApiKey'>;

type LiveJudgeScorer = Pick<ScorerDto, 'labels' | 'passingScore' | 'instructions' | 'model'>;
type LiveJudgeRun = Pick<RunDto, 'status'>;

export interface LiveJudgeInput {
  scorer: LiveJudgeScorer;
  run: LiveJudgeRun;
  artifacts: readonly ArtifactDto[];
  /**
   * Values to scrub from any provider reason before it is logged or persisted.
   * `OPENAI_API_KEY` is added automatically, because a provider error body is
   * the likeliest place for it to be echoed back (design D5).
   */
  secrets: readonly (string | undefined | null)[];
  config: LiveJudgeConfig;
}

interface ChatCompletionResponse {
  choices?: Array<{ message?: { content?: unknown } }>;
}

interface RawVerdict {
  classification: string;
  reasoning: string;
}

/**
 * A model-backed judge over the same evidence the deterministic judge reads.
 *
 * The provider returns only a label and a reason. The score and passing flag
 * come from the scorer's own label, so a verdict can never carry a value the
 * scorer does not declare, and `assertScorerVerdict` validates it unchanged.
 */
export async function judgeLive(input: LiveJudgeInput): Promise<ScorerVerdict> {
  const secrets = [...input.secrets, input.config.openaiApiKey];
  try {
    return await requestVerdict(input, secrets);
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    const message = redact(reason, secrets);
    if (error instanceof AppError) {
      throw new AppError(error.code, message, error.statusCode);
    }
    throw new AppError('resource_unavailable', message, 502);
  }
}

async function requestVerdict(
  input: LiveJudgeInput,
  secrets: Array<string | undefined | null>,
): Promise<ScorerVerdict> {
  const apiKey = input.config.openaiApiKey;
  if (!apiKey) {
    throw new AppError(
      'integration_not_configured',
      'OPENAI_API_KEY is not set; the live judge cannot call the provider',
      503,
    );
  }
  const model = input.scorer.model;
  if (!model) {
    throw new AppError('invalid_request', 'The live judge requires scorer.model', 400);
  }

  const baseUrl = (input.config.openaiBaseUrl ?? DEFAULT_BASE_URL).replace(/\/+$/, '');
  const response = await liveRequest({
    url: `${baseUrl}/chat/completions`,
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model,
      temperature: 0,
      response_format: { type: 'json_object' },
      messages: [
        { role: 'system', content: input.scorer.instructions },
        { role: 'user', content: buildEvidencePrompt(input) },
      ],
    }),
  });

  if (response.status < 200 || response.status >= 300) {
    const detail = redact(response.body, secrets).slice(0, MAX_ERROR_BODY_CHARS).trim();
    throw new AppError(
      'resource_unavailable',
      `Judge provider returned HTTP ${response.status}${detail ? `: ${detail}` : ''}`,
      502,
    );
  }

  const payload = readJson<ChatCompletionResponse>(response.body);
  const content = payload.choices?.[0]?.message?.content;
  if (typeof content !== 'string' || content.trim() === '') {
    throw new AppError('resource_unavailable', 'Judge provider returned no message content', 502);
  }

  const raw = parseVerdict(content);
  const label = input.scorer.labels.find((candidate) => candidate.value === raw.classification);
  if (!label) {
    throw new AppError(
      'resource_unavailable',
      `Judge returned label "${raw.classification}", which the scorer does not declare`,
      502,
    );
  }

  return {
    classification: label.value,
    score: label.score,
    passing: label.score >= input.scorer.passingScore,
    reasoning: raw.reasoning,
  };
}

function buildEvidencePrompt(input: LiveJudgeInput): string {
  const labels = input.scorer.labels
    .map((label) => {
      const description = label.description ? `: ${label.description}` : '';
      return `- ${label.value} (score ${label.score})${description}`;
    })
    .join('\n');

  const evidence = hydrateArtifacts(input.artifacts)
    .map((artifact) => {
      const body = truncate(artifact.content ?? '');
      return `--- ${artifact.kind} ${artifact.name} ---\n${body}`;
    })
    .join('\n\n');

  return [
    'Grade one completed agent run against the scorer labels below.',
    `Labels:\n${labels}`,
    `Passing score: ${input.scorer.passingScore}`,
    `Run status: ${input.run.status}`,
    'Respond with one JSON object and nothing else:',
    '{"classification": "<one of the label values above>", "reasoning": "<short justification>"}',
    'Artifacts:',
    evidence || '(no artifacts were recorded)',
  ].join('\n\n');
}

function truncate(text: string): string {
  return text.length > MAX_ARTIFACT_CHARS
    ? `${text.slice(0, MAX_ARTIFACT_CHARS)}\n[truncated]`
    : text;
}

function parseVerdict(content: string): RawVerdict {
  const text = stripCodeFence(content.trim());
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new AppError('resource_unavailable', 'Judge provider returned malformed JSON', 502);
  }
  if (typeof value !== 'object' || value === null) {
    throw new AppError('resource_unavailable', 'Judge provider returned a non-object verdict', 502);
  }
  const record = value as Record<string, unknown>;
  const classification = record.classification;
  if (typeof classification !== 'string' || classification.trim() === '') {
    throw new AppError(
      'resource_unavailable',
      'Judge provider returned no classification label',
      502,
    );
  }
  return {
    classification: classification.trim(),
    reasoning: typeof record.reasoning === 'string' ? record.reasoning : '',
  };
}

/** Models sometimes wrap JSON in a Markdown fence despite being asked not to. */
function stripCodeFence(text: string): string {
  const match = /^```(?:json)?\s*\n([\s\S]*?)\n?```$/i.exec(text);
  return match?.[1]?.trim() ?? text;
}
