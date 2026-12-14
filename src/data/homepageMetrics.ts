export type DownloadSource =
  | { type: 'pypi'; name: string }
  | { type: 'crates'; name: string };

export type HomepagePackageDefinition = {
  name: string;
  description: string;
  docsHref: string;
  logoSrc: string;
  logoDarkSrc: string;
  logoAlt: string;
  githubHref: string;
  githubRepo: string;
  downloadsHref: string;
  downloadSource: DownloadSource;
  fallbackStars: number;
  fallbackDownloads: number;
};

export type HomepagePackageMetrics = HomepagePackageDefinition & {
  stars: number;
  downloads: number;
};

export const homepagePackages: HomepagePackageDefinition[] = [
  {
    name: 'Model2Vec',
    description: 'State-of-the-art static embeddings, up to 30,000 times faster than transformer embeddings.',
    docsHref: '/packages/model2vec/introduction/',
    logoSrc: '/images/logos/model2vec_icon.webp',
    logoDarkSrc: '/images/logos/model2vec_icon_dark.webp',
    logoAlt: 'Model2Vec',
    githubHref: 'https://github.com/minishlab/model2vec',
    githubRepo: 'minishlab/model2vec',
    downloadsHref: 'https://pypi.org/project/model2vec/',
    downloadSource: { type: 'pypi', name: 'model2vec' },
    fallbackStars: 2300,
    fallbackDownloads: 11000000,
  },
  {
    name: 'Semble',
    description: 'Fast and accurate code search for agents.',
    docsHref: '/packages/semble/introduction/',
    logoSrc: '/images/logos/semble_icon.webp',
    logoDarkSrc: '/images/logos/semble_icon_dark.webp',
    logoAlt: 'Semble',
    githubHref: 'https://github.com/minishlab/semble',
    githubRepo: 'minishlab/semble',
    downloadsHref: 'https://pypi.org/project/semble/',
    downloadSource: { type: 'pypi', name: 'semble' },
    fallbackStars: 6522,
    fallbackDownloads: 834000,
  },
  {
    name: 'SemHash',
    description: 'Multimodal semantic deduplication, outlier filtering, and representative sampling.',
    docsHref: '/packages/semhash/introduction/',
    logoSrc: '/images/logos/semhash_icon.webp',
    logoDarkSrc: '/images/logos/semhash_icon_dark.webp',
    logoAlt: 'SemHash',
    githubHref: 'https://github.com/minishlab/semhash',
    githubRepo: 'minishlab/semhash',
    downloadsHref: 'https://pypi.org/project/semhash/',
    downloadSource: { type: 'pypi', name: 'semhash' },
    fallbackStars: 981,
    fallbackDownloads: 1000000,
  },
  {
    name: 'Vicinity',
    description: 'Flexible nearest neighbor search with multiple backends and evaluation.',
    docsHref: '/packages/vicinity/introduction/',
    logoSrc: '/images/logos/vicinity_icon.webp',
    logoDarkSrc: '/images/logos/vicinity_icon_dark.webp',
    logoAlt: 'Vicinity',
    githubHref: 'https://github.com/minishlab/vicinity',
    githubRepo: 'minishlab/vicinity',
    downloadsHref: 'https://pypi.org/project/vicinity/',
    downloadSource: { type: 'pypi', name: 'vicinity' },
    fallbackStars: 351,
    fallbackDownloads: 2000000,
  },
  {
    name: 'Tokenlearn',
    description: 'Pre-train Model2Vec models on large corpora with efficient embedding distillation.',
    docsHref: '/packages/tokenlearn/usage/',
    logoSrc: '/images/logos/tokenlearn_icon.webp',
    logoDarkSrc: '/images/logos/tokenlearn_icon_dark.webp',
    logoAlt: 'Tokenlearn',
    githubHref: 'https://github.com/minishlab/tokenlearn',
    githubRepo: 'minishlab/tokenlearn',
    downloadsHref: 'https://pypi.org/project/tokenlearn/',
    downloadSource: { type: 'pypi', name: 'tokenlearn' },
    fallbackStars: 113,
    fallbackDownloads: 9000,
  },
  {
    name: 'Model2Vec-rs',
    description: 'High-performance Rust inference for Model2Vec models with low-overhead deployment.',
    docsHref: '/packages/model2vec-rs/usage/',
    logoSrc: '/images/logos/model2vec_rs_icon.webp',
    logoDarkSrc: '/images/logos/model2vec_rs_icon_dark.webp',
    logoAlt: 'Model2Vec-rs',
    githubHref: 'https://github.com/minishlab/model2vec-rs',
    githubRepo: 'minishlab/model2vec-rs',
    downloadsHref: 'https://crates.io/crates/model2vec-rs',
    downloadSource: { type: 'crates', name: 'model2vec-rs' },
    fallbackStars: 244,
    fallbackDownloads: 664454,
  },
];

type GithubRepoResponse = {
  stargazers_count?: number;
};

type CratesIoResponse = {
  crate?: {
    downloads?: number;
  };
};

type PepyResponse = {
  total_downloads?: number;
};

type HuggingFaceModelResponse = {
  downloadsAllTime?: number;
};

const PEPY_API_KEY = import.meta.env.PEPY_API_KEY;
const GITHUB_TOKEN = import.meta.env.MINISH_GITHUB_TOKEN;
const REQUEST_HEADERS = {
  Accept: 'application/json',
  'User-Agent': 'minish-docs-build',
};
const HUGGING_FACE_AUTHOR = 'minishlab';

let homepageMetricsPromise: Promise<HomepagePackageMetrics[]> | undefined;
let huggingFaceDownloadsPromise: Promise<number | undefined> | undefined;

async function fetchJson<T>(url: string, extraHeaders: Record<string, string> = {}) {
  const response = await fetch(url, {
    headers: {
      ...REQUEST_HEADERS,
      ...extraHeaders,
    },
  });

  if (!response.ok) {
    throw new Error(`Request failed for ${url}: ${response.status}`);
  }

  return (await response.json()) as T;
}

async function fetchGithubStars(githubRepo: string) {
  const data = await fetchJson<GithubRepoResponse>(`https://api.github.com/repos/${githubRepo}`, {
    ...(GITHUB_TOKEN ? { Authorization: `Bearer ${GITHUB_TOKEN}` } : {}),
  });
  return typeof data.stargazers_count === 'number' ? data.stargazers_count : undefined;
}

async function fetchDownloads(source: DownloadSource) {
  if (source.type === 'crates') {
    const data = await fetchJson<CratesIoResponse>(`https://crates.io/api/v1/crates/${source.name}`);
    return typeof data.crate?.downloads === 'number' ? data.crate.downloads : undefined;
  }

  // PyPI does not expose all-time download counts, so Python package totals use Pepy when available.
  if (!PEPY_API_KEY) {
    return undefined;
  }

  const data = await fetchJson<PepyResponse>(
    `https://api.pepy.tech/api/v2/projects/${source.name}`,
    { 'X-API-Key': PEPY_API_KEY },
  );

  return typeof data.total_downloads === 'number' ? data.total_downloads : undefined;
}

async function fetchHuggingFaceDownloads() {
  const params = new URLSearchParams({
    author: HUGGING_FACE_AUTHOR,
    limit: '100',
    'expand[]': 'downloadsAllTime',
  });
  const models = await fetchJson<HuggingFaceModelResponse[]>(
    `https://huggingface.co/api/models?${params.toString()}`,
  );

  return models.reduce((sum, model) => sum + (model.downloadsAllTime ?? 0), 0);
}

async function resolvePackageMetrics(pkg: HomepagePackageDefinition): Promise<HomepagePackageMetrics> {
  const [stars, downloads] = await Promise.all([
    fetchGithubStars(pkg.githubRepo).catch(() => undefined),
    fetchDownloads(pkg.downloadSource).catch(() => undefined),
  ]);

  return {
    ...pkg,
    stars: stars ?? pkg.fallbackStars,
    downloads: downloads ?? pkg.fallbackDownloads,
  };
}

export async function getHomepagePackageMetrics() {
  homepageMetricsPromise ??= Promise.all(homepagePackages.map(resolvePackageMetrics));
  return homepageMetricsPromise;
}

export async function getHomepageTotals() {
  const [packages, modelDownloads] = await Promise.all([
    getHomepagePackageMetrics(),
    (huggingFaceDownloadsPromise ??=
      fetchHuggingFaceDownloads().catch(() => undefined)),
  ]);

  return packages.reduce(
    (totals, pkg) => ({
      stars: totals.stars + pkg.stars,
      downloads: totals.downloads + pkg.downloads,
      modelDownloads: totals.modelDownloads,
    }),
    {
      stars: 0,
      downloads: 0,
      modelDownloads,
    },
  );
}

export function formatCompactNumber(value: number) {
  if (value < 1000) {
    return `${value}`;
  }

  // One decimal for short values (6.4k, 2.2M), none from three digits up (386k, not 386.4k).
  const leading = value / 1000 ** Math.floor(Math.log10(value) / 3);
  return new Intl.NumberFormat('en', {
    notation: 'compact',
    maximumFractionDigits: leading >= 100 ? 0 : 1,
  })
    .format(value)
    .replace('K', 'k');
}

export function formatExactNumber(value: number) {
  return new Intl.NumberFormat('en').format(value);
}
