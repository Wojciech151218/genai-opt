import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import EfficiencyCurveChart from '@/features/database-explorer/charts/EfficiencyCurveChart';
import FitnessConvergenceChart from '@/features/database-explorer/charts/FitnessConvergenceChart';
import PhaseDurationChart from '@/features/database-explorer/charts/PhaseDurationChart';
import PopulationDistributionChart from '@/features/database-explorer/charts/PopulationDistributionChart';
import TokenUsageChart from '@/features/database-explorer/charts/TokenUsageChart';
import { formatName } from '@/utils/formatters';
import { createZipArchive } from '@/utils/zipBuilder';

const FALLBACK_CSS_VARS = {
  '--bg-dark': '#0f172a',
  '--modern-surface': '#1e1f20',
  '--glass-bg': '#18181b',
  '--glass-border': 'rgba(148, 163, 184, 0.25)',
  '--text-primary': '#f8fafc',
  '--text-secondary': '#94a3b8',
  '--status-running': '#10b981',
  '--status-paused': '#f59e0b',
  '--status-stopped': '#ef4444',
  '--primary-glow': '#38bdf8',
};

const SVG_OPEN_TAG_RE = /<svg\b([^>]*)>/i;
const SVG_EXTRACT_RE = /<svg\b[\s\S]*?<\/svg>/i;
const CSS_VAR_RE = /var\((--[a-zA-Z0-9-_]+)\)/g;
const VIEWBOX_RE = /viewBox="([^"]+)"/i;
const NOOP = () => {};

/**
 * Sanitizes an experiment identifier into a safe filename stem.
 * @param {string | null | undefined} experimentId
 * @returns {string}
 */
export function sanitizeArchiveName(experimentId) {
  const cleaned = (experimentId || 'experiment')
    .trim()
    .replace(/[^a-zA-Z0-9._-]+/g, '_')
    .replace(/^_+|_+$/g, '');
  return cleaned || 'experiment';
}

/**
 * Escapes a single CSV field according to RFC 4180.
 * @param {unknown} value
 * @returns {string}
 */
function escapeCsvField(value) {
  if (value == null) return '';
  const text = String(value);
  if (/[",\n\r]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

/**
 * Serializes column headers and rows into a UTF-8 CSV string with CRLF line endings.
 * @param {string[]} headers
 * @param {Array<Array<unknown>>} rows
 * @returns {string}
 */
function toCsv(headers, rows) {
  const lines = [
    headers.map(escapeCsvField).join(','),
    ...rows.map((row) => row.map(escapeCsvField).join(',')),
  ];
  return `${lines.join('\r\n')}\r\n`;
}

/**
 * Escapes XML special characters for text nodes inside SVG headers.
 * @param {string} text
 * @returns {string}
 */
function escapeXml(text) {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/**
 * Reads active theme CSS variables from the document root (falling back in non-DOM runtimes).
 * @returns {Record<string, string>}
 */
function readThemePalette() {
  const palette = { ...FALLBACK_CSS_VARS };
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return palette;
  }
  const computed = window.getComputedStyle(document.documentElement);
  for (const key of Object.keys(FALLBACK_CSS_VARS)) {
    const val = computed.getPropertyValue(key).trim();
    if (val) {
      palette[key] = val;
    }
  }
  return palette;
}

/**
 * Turns rendered chart markup into a standalone SVG file with resolved colors, background, and title.
 * @param {string} renderedMarkup
 * @param {string} title
 * @param {Record<string, string>} palette
 * @returns {string | null}
 */
function extractStandaloneSvg(renderedMarkup, title, palette) {
  const match = renderedMarkup.match(SVG_EXTRACT_RE);
  if (!match) return null;

  let svg = match[0].replace(CSS_VAR_RE, (_, varName) => palette[varName] || '#94a3b8');

  const viewBoxMatch = svg.match(VIEWBOX_RE);
  const [vx, vy, vw, vh] = viewBoxMatch
    ? viewBoxMatch[1].split(/\s+/).map(Number)
    : [0, 0, 780, 320];

  const headerHeight = 40;
  const padX = 16;
  const padBottom = 12;
  const outX = vx - padX;
  const outY = vy - headerHeight;
  const outW = vw + padX * 2;
  const outH = vh + headerHeight + padBottom;

  const bgColor = palette['--bg-dark'] || '#0f172a';
  const titleColor = palette['--text-primary'] || '#f8fafc';

  svg = svg.replace(SVG_OPEN_TAG_RE, (_, rawAttrs) => {
    const cleanedAttrs = rawAttrs
      .replace(/\s*style="[^"]*"/gi, '')
      .replace(/\s*viewBox="[^"]*"/gi, '')
      .replace(/\s*xmlns="[^"]*"/gi, '')
      .replace(/\s*width="[^"]*"/gi, '')
      .replace(/\s*height="[^"]*"/gi, '');

    return (
      `<svg xmlns="http://www.w3.org/2000/svg" width="${outW}" height="${outH}" ` +
      `viewBox="${outX} ${outY} ${outW} ${outH}" ` +
      `font-family="Inter, -apple-system, BlinkMacSystemFont, sans-serif"${cleanedAttrs}>` +
      `<rect x="${outX}" y="${outY}" width="${outW}" height="${outH}" rx="12" fill="${bgColor}" />` +
      `<text x="${vx + 4}" y="${vy - 14}" fill="${titleColor}" font-size="14" font-weight="600">` +
      `${escapeXml(title)}</text>`
    );
  });

  return `<?xml version="1.0" encoding="UTF-8"?>\n${svg}\n`;
}

/**
 * Emits a standalone placeholder SVG when a chart has no plottable data yet.
 * @param {string} title
 * @param {string} message
 * @param {Record<string, string>} palette
 * @returns {string}
 */
function buildPlaceholderSvg(title, message, palette) {
  const width = 812;
  const height = 372;
  const bgColor = palette['--bg-dark'] || '#0f172a';
  const borderColor = palette['--glass-border'] || 'rgba(148, 163, 184, 0.25)';
  const titleColor = palette['--text-primary'] || '#f8fafc';
  const mutedColor = palette['--text-secondary'] || '#94a3b8';

  return (
    `<?xml version="1.0" encoding="UTF-8"?>\n` +
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" ` +
    `viewBox="0 0 ${width} ${height}" ` +
    `font-family="Inter, -apple-system, BlinkMacSystemFont, sans-serif">` +
    `<rect x="0" y="0" width="${width}" height="${height}" rx="12" fill="${bgColor}" />` +
    `<text x="20" y="26" fill="${titleColor}" font-size="14" font-weight="600">` +
    `${escapeXml(title)}</text>` +
    `<rect x="20" y="44" width="${width - 40}" height="${height - 64}" rx="8" ` +
    `fill="none" stroke="${borderColor}" stroke-dasharray="6 4" />` +
    `<text x="${width / 2}" y="${height / 2 + 12}" text-anchor="middle" ` +
    `fill="${mutedColor}" font-size="13">${escapeXml(message)}</text>` +
    `</svg>\n`
  );
}

/**
 * Builds CSV files for all five Database Explorer analytics charts.
 * @param {Array<Record<string, any>>} checkpoints
 * @param {Record<string, any> | null} checkpointDetail
 * @returns {Array<{ name: string, content: string }>}
 */
export function buildAnalyticsCsvEntries(checkpoints, checkpointDetail) {
  // 1. Fitness Convergence
  const fitnessRows = checkpoints
    .filter((cp) => cp.best_fitness != null)
    .map((cp) => {
      const best = cp.best_fitness;
      const mean = cp.mean_fitness ?? best;
      return [
        cp.id,
        cp.iteration,
        cp.phase,
        best,
        mean,
        Number((best - mean).toFixed(6)),
      ];
    });

  // 2. Token Usage
  const totalBudget = checkpoints.reduce((sum, cp) => sum + (cp.total_tokens ?? 0), 0);
  let cumulativeTokens = 0;
  const tokenRows = checkpoints.map((cp) => {
    const stepTokens = cp.total_tokens ?? 0;
    cumulativeTokens += stepTokens;
    const sharePct = totalBudget > 0 ? Number(((stepTokens / totalBudget) * 100).toFixed(2)) : 0;
    return [cp.id, cp.iteration, cp.phase, stepTokens, cumulativeTokens, sharePct];
  });

  // 3. Phase Duration
  const iterTotals = new Map();
  checkpoints.forEach((cp) => {
    const prev = iterTotals.get(cp.iteration) || 0;
    iterTotals.set(cp.iteration, prev + (cp.total_duration_seconds ?? 0));
  });
  const durationRows = checkpoints.map((cp) => [
    cp.iteration,
    cp.phase,
    cp.id,
    cp.total_duration_seconds ?? 0,
    Number((iterTotals.get(cp.iteration) || 0).toFixed(4)),
  ]);

  // 4. Population Distribution (for selected checkpoint)
  const populationRows = [];
  if (checkpointDetail) {
    const meanFitness = checkpointDetail.mean_fitness;
    const appendGroup = (groupName, members) => {
      (members || []).forEach((member, idx) => {
        const label = member.id ? formatName(String(member.id)) : `${groupName} #${idx + 1}`;
        const delta =
          member.fitness != null && meanFitness != null
            ? Number((member.fitness - meanFitness).toFixed(4))
            : '';
        populationRows.push([
          checkpointDetail.id,
          checkpointDetail.iteration,
          checkpointDetail.phase,
          groupName,
          label,
          member.fitness ?? '',
          meanFitness ?? '',
          delta,
        ]);
      });
    };
    appendGroup('Parents', checkpointDetail.population);
    appendGroup('Offspring', checkpointDetail.offspring_population);
  }

  // 5. Efficiency Curve
  let effTokens = 0;
  let peakSoFar = null;
  const efficiencyRows = [];
  checkpoints.forEach((cp) => {
    effTokens += cp.total_tokens ?? 0;
    if (cp.best_fitness != null) {
      peakSoFar = peakSoFar == null ? cp.best_fitness : Math.max(peakSoFar, cp.best_fitness);
      const per1k = effTokens > 0 ? Number(((peakSoFar / effTokens) * 1000).toFixed(4)) : '';
      efficiencyRows.push([
        cp.id,
        cp.iteration,
        cp.phase,
        effTokens,
        cp.best_fitness,
        peakSoFar,
        per1k,
      ]);
    }
  });

  return [
    {
      name: 'csv/fitness_convergence.csv',
      content: toCsv(
        ['checkpoint_id', 'iteration', 'phase', 'best_fitness', 'mean_fitness', 'lead_best_minus_mean'],
        fitnessRows
      ),
    },
    {
      name: 'csv/token_usage.csv',
      content: toCsv(
        ['checkpoint_id', 'iteration', 'phase', 'step_tokens', 'cumulative_tokens', 'budget_share_pct'],
        tokenRows
      ),
    },
    {
      name: 'csv/phase_duration.csv',
      content: toCsv(
        ['iteration', 'phase', 'checkpoint_id', 'duration_seconds', 'iteration_total_seconds'],
        durationRows
      ),
    },
    {
      name: 'csv/population_distribution.csv',
      content: toCsv(
        [
          'checkpoint_id',
          'iteration',
          'phase',
          'group',
          'genome_id',
          'fitness',
          'step_mean_fitness',
          'delta_vs_mean',
        ],
        populationRows
      ),
    },
    {
      name: 'csv/efficiency_curve.csv',
      content: toCsv(
        [
          'checkpoint_id',
          'iteration',
          'phase',
          'cumulative_tokens',
          'step_best_fitness',
          'peak_fitness_so_far',
          'peak_fitness_per_1k_tokens',
        ],
        efficiencyRows
      ),
    },
  ];
}

/**
 * Renders all five analytics charts to standalone SVG strings with resolved CSS theme colors.
 * @param {{
 *   experimentId?: string,
 *   checkpoints: Array<Record<string, any>>,
 *   checkpointDetail: Record<string, any> | null,
 *   selectedCheckpointId: number | null
 * }} params
 * @returns {Array<{ name: string, content: string }>}
 */
export function buildAnalyticsSvgEntries({
  experimentId,
  checkpoints,
  checkpointDetail,
  selectedCheckpointId,
}) {
  const palette = readThemePalette();
  const suffix = experimentId ? ` — ${experimentId}` : '';
  const popTitle = checkpointDetail
    ? `Population Fitness (Iter ${checkpointDetail.iteration} • ${formatName(checkpointDetail.phase)})${suffix}`
    : `Population Fitness Distribution${suffix}`;

  const chartSpecs = [
    {
      name: 'svg/fitness_convergence.svg',
      title: `Fitness Convergence${suffix}`,
      emptyMessage: 'No fitness data recorded yet.',
      element: createElement(FitnessConvergenceChart, {
        checkpoints,
        selectedCheckpointId,
        onSelectCheckpoint: NOOP,
      }),
    },
    {
      name: 'svg/token_usage.svg',
      title: `Token Usage & Cumulative Budget${suffix}`,
      emptyMessage: 'No token usage data recorded yet.',
      element: createElement(TokenUsageChart, {
        checkpoints,
        selectedCheckpointId,
        onSelectCheckpoint: NOOP,
      }),
    },
    {
      name: 'svg/phase_duration.svg',
      title: `Phase Duration Breakdown${suffix}`,
      emptyMessage: 'No phase duration data recorded yet.',
      element: createElement(PhaseDurationChart, {
        checkpoints,
        selectedCheckpointId,
        onSelectCheckpoint: NOOP,
      }),
    },
    {
      name: 'svg/population_distribution.svg',
      title: popTitle,
      emptyMessage: 'No genome population recorded in the selected checkpoint.',
      element: createElement(PopulationDistributionChart, {
        checkpointDetail,
      }),
    },
    {
      name: 'svg/efficiency_curve.svg',
      title: `Cost Efficiency (Fitness vs. Tokens)${suffix}`,
      emptyMessage: 'No fitness and token data recorded yet.',
      element: createElement(EfficiencyCurveChart, {
        checkpoints,
        selectedCheckpointId,
        onSelectCheckpoint: NOOP,
      }),
    },
  ];

  return chartSpecs.map((spec) => {
    const html = renderToStaticMarkup(spec.element);
    const svgContent =
      extractStandaloneSvg(html, spec.title, palette) ||
      buildPlaceholderSvg(spec.title, spec.emptyMessage, palette);
    return { name: spec.name, content: svgContent };
  });
}

/**
 * Builds the complete ZIP archive bytes (svg/ + csv/) for an experiment.
 * @param {{
 *   experimentId?: string,
 *   checkpoints: Array<Record<string, any>>,
 *   checkpointDetail: Record<string, any> | null,
 *   selectedCheckpointId: number | null
 * }} params
 * @returns {{ fileName: string, bytes: Uint8Array, fileCount: number }}
 */
export function buildAnalyticsZip(params) {
  const svgEntries = buildAnalyticsSvgEntries(params);
  const csvEntries = buildAnalyticsCsvEntries(params.checkpoints, params.checkpointDetail);
  const allEntries = [...svgEntries, ...csvEntries];
  const fileName = `${sanitizeArchiveName(params.experimentId)}.zip`;
  return {
    fileName,
    bytes: createZipArchive(allEntries),
    fileCount: allEntries.length,
  };
}

/**
 * Generates and triggers a browser download of `<experiment_id>.zip` containing SVG and CSV files.
 * @param {{
 *   experimentId?: string,
 *   checkpoints: Array<Record<string, any>>,
 *   checkpointDetail: Record<string, any> | null,
 *   selectedCheckpointId: number | null
 * }} params
 */
export function downloadAnalyticsZip(params) {
  const { fileName, bytes } = buildAnalyticsZip(params);
  const blob = new Blob([bytes], { type: 'application/zip' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = fileName;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
