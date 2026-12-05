import { createHash } from 'node:crypto';
import { readFileSync, statSync } from 'node:fs';
import type { ArtifactDto, RunDto, ScorerDto, ScorerLabelDto } from '../shared/types';

export interface ScorerVerdict {
  classification: string;
  score: number;
  passing: boolean;
  reasoning: string;
}

export type JudgeScorer = Pick<ScorerDto, 'labels' | 'passingScore'>;

type JudgeRun = Pick<RunDto, 'status'>;

const PASS_PATTERN =
  /\b(?:all\s+)?(?:tests?\s+)?(?:pass(?:ed|ing)?|success(?:ful)?)\b|\b0\s+(?:failed|failures?|errors?)\b/i;
const FAIL_PATTERN =
  /\b(?:fail(?:ed|ing|ures?)?|error(?:s)?|not\s+ok|broken)\b|\b[1-9]\d*\s+(?:failed|failures?|failing)\b|exit(?:ed)?\s+(?:with\s+)?(?:code\s+)?[1-9]/i;
const ACTIONABLE_FINDING = /(?:^|[\s`(])(?:[\w.@/-]+\.[A-Za-z0-9]+):\d+(?::\d+)?/m;
const DIFF_HEADER = /^diff --git a\/(.+?) b\/(.+)$/gm;
const MAX_HYDRATED_ARTIFACT_BYTES = 1_000_000;

function compareText(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function hydratedContent(artifact: ArtifactDto): string {
  if (artifact.content !== null) return artifact.content;
  if (!artifact.path) return '';
  try {
    const info = statSync(artifact.path);
    if (!info.isFile() || info.size > MAX_HYDRATED_ARTIFACT_BYTES) return '';
    return readFileSync(artifact.path, 'utf8');
  } catch {
    return '';
  }
}

function contentOf(artifact: ArtifactDto): string {
  return artifact.content ?? '';
}

/**
 * Materialises the evidence both judges read. The deterministic judge has
 * always hydrated a disk-backed artifact on demand; the live judge needs the
 * same text, so the hydration is exported rather than duplicated.
 */
export function hydrateArtifacts(artifacts: readonly ArtifactDto[]): ArtifactDto[] {
  return artifacts.map((artifact) => ({
    ...artifact,
    content: hydratedContent(artifact),
  }));
}

function artifactsOf(artifacts: readonly ArtifactDto[], kind: ArtifactDto['kind']): ArtifactDto[] {
  return artifacts.filter((artifact) => artifact.kind === kind);
}

/**
 * A stable tie-breaker drawn from the evidence itself. The judge must not use
 * `Math.random()` or the clock, so seeded variation is a small, repeatable
 * offset derived from the artifact names and contents.
 */
function evidenceDrift(artifacts: readonly ArtifactDto[]): number {
  const digest = createHash('sha256');
  for (const artifact of [...artifacts].sort(
    (a, b) =>
      compareText(a.kind, b.kind) ||
      compareText(a.name, b.name) ||
      compareText(contentOf(a), contentOf(b)) ||
      compareText(a.sha256, b.sha256),
  )) {
    digest.update(artifact.kind);
    digest.update('\0');
    digest.update(artifact.name);
    digest.update('\0');
    digest.update(artifact.sha256);
    digest.update('\0');
    digest.update(contentOf(artifact));
    digest.update('\0');
  }
  return digest.digest().readUInt32BE(0) / 0xffffffff;
}

function countChangedFiles(diff: string): number {
  const paths = new Set<string>();
  for (const match of diff.matchAll(DIFF_HEADER)) {
    paths.add(`${match[1] ?? ''}\0${match[2] ?? ''}`);
  }
  return paths.size;
}

function clamp(value: number): number {
  return Math.min(1, Math.max(0, value));
}

/**
 * Failure signals win over a passing phrase: `2 failed, 10 passed` reports a
 * run that failed even though the word "passed" also appears.
 */
function testOutcome(output: string): 'pass' | 'fail' | 'unknown' {
  const nonzeroFailures =
    /\b(?:[1-9]\d*\s+(?:failed|failures?|failing|errors?)|(?:failed|failures?|failing|errors?)\s*[:=]?\s*[1-9]\d*)\b/i.test(
      output,
    );
  const zeroFailures =
    /\b(?:0\s+(?:failed|failures?|errors?)|(?:failed|failures?|errors?)\s*[:=]?\s*0|no\s+(?:failures?|errors?))\b/i.test(
      output,
    );
  if (nonzeroFailures) return 'fail';
  if (zeroFailures) return 'pass';
  if (
    /\bnot\s+ok\b/i.test(output) ||
    /exit(?:ed)?\s+(?:with\s+)?(?:code\s+)?[1-9]/i.test(output)
  ) {
    return 'fail';
  }
  if (PASS_PATTERN.test(output)) return 'pass';
  if (FAIL_PATTERN.test(output)) return 'fail';
  return 'unknown';
}

function nearestLabel(labels: readonly ScorerLabelDto[], score: number): ScorerLabelDto | null {
  let best: ScorerLabelDto | null = null;
  for (const label of labels) {
    if (best === null) {
      best = label;
      continue;
    }
    const distance = Math.abs(label.score - score);
    const bestDistance = Math.abs(best.score - score);
    // Ties go to the higher-scoring label: an exact half-way evidence score
    // should not under-credit work that also earned the stronger label.
    if (distance < bestDistance || (distance === bestDistance && label.score > best.score)) {
      best = label;
    }
  }
  return best;
}

/**
 * Deterministic demo judge over a run's artifacts.
 *
 * It reads only `(scorer, run, artifacts)` — no database, clock, or randomness —
 * and scores three things: whether tests were run and what they reported,
 * whether review findings are actionable (file and line), and whether the diff
 * is scoped. The raw score is then mapped onto the scorer's own label set, so a
 * verdict can never carry a label or score the scorer does not define.
 */
export function judge(
  scorer: JudgeScorer,
  run: JudgeRun,
  artifacts: readonly ArtifactDto[],
): ScorerVerdict {
  const findings: string[] = [];
  let raw = 0;
  const hydrated = hydrateArtifacts(artifacts);

  const testArtifacts = artifactsOf(hydrated, 'TEST_OUTPUT');
  if (testArtifacts.length > 0) {
    const output = testArtifacts.map(contentOf).join('\n');
    const outcome = testOutcome(output);
    raw += outcome === 'fail' ? 0.05 : outcome === 'pass' ? 0.35 : 0.15;
    findings.push(
      outcome === 'fail'
        ? 'test output present but reports failures'
        : outcome === 'pass'
          ? 'test output present and passing'
          : 'test output present without a clear outcome',
    );
  } else {
    findings.push('no test output');
  }

  const reviewArtifacts = artifactsOf(hydrated, 'REVIEW');
  if (reviewArtifacts.length > 0) {
    const review = reviewArtifacts.map(contentOf).join('\n');
    raw += 0.15;
    if (ACTIONABLE_FINDING.test(review)) {
      raw += 0.15;
      findings.push('review findings cite a file and line');
    } else {
      findings.push('review present without a file-and-line finding');
    }
    if (/\[(?:blocking|critical)\]/i.test(review)) {
      raw -= 0.1;
      findings.push('review contains blocking findings');
    }
  } else {
    findings.push('no review artifact');
  }

  const diffArtifacts = artifactsOf(hydrated, 'DIFF');
  if (diffArtifacts.length > 0) {
    const changedFiles = countChangedFiles(diffArtifacts.map(contentOf).join('\n'));
    raw += 0.15;
    if (changedFiles === 0) {
      findings.push('diff artifact present');
    } else if (changedFiles <= 10) {
      raw += 0.1;
      findings.push(`diff is scoped to ${changedFiles} file${changedFiles === 1 ? '' : 's'}`);
    } else if (changedFiles > 25) {
      raw -= 0.15;
      findings.push(`diff spans ${changedFiles} files`);
    } else {
      findings.push(`diff spans ${changedFiles} files`);
    }
  } else {
    findings.push('no diff artifact');
  }

  if (artifactsOf(hydrated, 'FINDINGS').length > 0) {
    raw += 0.05;
    findings.push('findings artifact present');
  }

  if (hydrated.length === 0) {
    findings.length = 0;
    findings.push('no artifacts were recorded, so there is no evidence to score');
  } else {
    raw += (evidenceDrift(hydrated) - 0.5) * 0.06;
  }

  const score = clamp(raw);
  const label = nearestLabel(scorer.labels, score);
  if (label === null) {
    return {
      classification: '',
      score: 0,
      passing: false,
      reasoning: 'The scorer defines no labels, so the evidence cannot be classified.',
    };
  }

  const reasonPrefix = run.status === 'SUCCEEDED' ? 'Completed run' : `Run ended ${run.status}`;
  return {
    classification: label.value,
    score: label.score,
    passing: label.score >= scorer.passingScore,
    reasoning: `${reasonPrefix}: ${findings.join('; ')}.`,
  };
}
