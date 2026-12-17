import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const SEMVER_RE =
  /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$/;

/**
 * Parse a SemVer 2.0.0 version string without a leading `v` prefix.
 * @param {string} version
 * @returns {{ major: number, minor: number, patch: number, pre: string[] | null } | null}
 */
export function parseSemver(version) {
  if (typeof version !== "string") return null;
  const m = SEMVER_RE.exec(version.trim());
  if (!m) return null;
  return {
    major: Number(m[1]),
    minor: Number(m[2]),
    patch: Number(m[3]),
    pre: m[4] ? m[4].split(".") : null,
  };
}

/**
 * Compare two SemVer 2.0.0 strings (-1, 0, or 1).
 * @param {string} a
 * @param {string} b
 * @returns {-1 | 0 | 1}
 */
export function compareSemver(a, b) {
  const pa = parseSemver(a);
  const pb = parseSemver(b);
  if (!pa || !pb) {
    throw new Error(`Cannot compare invalid semver values: "${a}" vs "${b}"`);
  }

  for (const key of ["major", "minor", "patch"]) {
    if (pa[key] !== pb[key]) {
      return pa[key] < pb[key] ? -1 : 1;
    }
  }

  if (pa.pre === null && pb.pre === null) return 0;
  if (pa.pre === null) return 1;
  if (pb.pre === null) return -1;

  const len = Math.max(pa.pre.length, pb.pre.length);
  for (let i = 0; i < len; i++) {
    if (i >= pa.pre.length) return -1;
    if (i >= pb.pre.length) return 1;
    const ia = pa.pre[i];
    const ib = pb.pre[i];
    if (ia === ib) continue;

    const na = /^\d+$/.test(ia);
    const nb = /^\d+$/.test(ib);
    if (na && nb) {
      const va = Number(ia);
      const vb = Number(ib);
      if (va !== vb) return va < vb ? -1 : 1;
    } else if (na !== nb) {
      return na ? -1 : 1;
    } else {
      return ia < ib ? -1 : 1;
    }
  }
  return 0;
}

/**
 * Extract the non-empty Markdown body under `## [<version>]` from CHANGELOG.md.
 * @param {string} changelog
 * @param {string} version
 * @returns {string | null}
 */
export function extractChangelogSection(changelog, version) {
  if (typeof changelog !== "string" || typeof version !== "string" || !version.trim()) {
    return null;
  }
  const normalized = changelog.replace(/\r\n/g, "\n");
  const escaped = version.trim().replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const headingRe = new RegExp(`^## \\[${escaped}\\](?:\\s+-\\s*[^\\n]*)?\\s*$`, "m");
  const match = headingRe.exec(normalized);
  if (!match) return null;

  const afterHeading = normalized.slice(match.index + match[0].length);
  const nextHeading = /^## \[/m.exec(afterHeading);
  const body = (nextHeading ? afterHeading.slice(0, nextHeading.index) : afterHeading).trim();
  return body.length > 0 ? body : null;
}

/**
 * Evaluate whether the current repository version should publish, skip, or fail.
 * @param {{
 *   version: string,
 *   lockVersion?: string | null,
 *   latestPublished?: string | null,
 *   isPublished: boolean,
 *   tagExists: boolean,
 *   hasChangelog: boolean,
 * }} state
 * @returns {{ action: "publish" | "skip" | "error", reason: string }}
 */
export function evaluateReleaseState({
  version,
  lockVersion = null,
  latestPublished = null,
  isPublished,
  tagExists,
  hasChangelog,
}) {
  if (!parseSemver(version)) {
    return {
      action: "error",
      reason: `Invalid semver version in package.json: "${version}".`,
    };
  }

  if (isPublished && tagExists) {
    return {
      action: "skip",
      reason: `Version ${version} is already published on npm and tagged v${version}.`,
    };
  }

  if (isPublished && !tagExists) {
    return {
      action: "skip",
      reason: `Version ${version} is already published on npm without git tag v${version}; skipping to avoid tagging a later commit.`,
    };
  }

  if (!isPublished && tagExists) {
    return {
      action: "error",
      reason: `Git tag v${version} already exists on remote, but ${version} is not published on npm. Delete the premature tag or increment the version.`,
    };
  }

  if (lockVersion && lockVersion !== version) {
    return {
      action: "error",
      reason: `package-lock.json version (${lockVersion}) does not match package.json version (${version}).`,
    };
  }

  if (latestPublished && compareSemver(version, latestPublished) <= 0) {
    return {
      action: "error",
      reason: `Version ${version} must be incremented past latest published npm version ${latestPublished}.`,
    };
  }

  if (!hasChangelog) {
    return {
      action: "error",
      reason: `CHANGELOG.md is missing a non-empty "## [${version}]" section.`,
    };
  }

  return {
    action: "publish",
    reason: `Version ${version} is ready to publish to npm and tag v${version}.`,
  };
}

function queryPublishedVersions(pkgName, cwd) {
  try {
    const out = execFileSync("npm", ["view", pkgName, "versions", "--json"], {
      cwd,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    }).trim();
    if (!out) return [];
    const parsed = JSON.parse(out);
    if (Array.isArray(parsed)) return parsed.map(String);
    if (typeof parsed === "string") return [parsed];
    return [];
  } catch (err) {
    const stderr = String(err?.stderr || "");
    const stdout = String(err?.stdout || "");
    const combined = `${stderr}\n${stdout}`;
    if (/\bE404\b|404 Not Found/i.test(combined)) {
      return [];
    }
    throw new Error(`Failed to query npm versions for ${pkgName}: ${stderr || err.message}`);
  }
}

function checkTagExists(tag, cwd, remote) {
  let hasRemote = false;
  try {
    execFileSync("git", ["remote", "get-url", remote], {
      cwd,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });
    hasRemote = true;
  } catch {
    hasRemote = false;
  }

  if (hasRemote) {
    const out = execFileSync("git", ["ls-remote", "--tags", remote, `refs/tags/${tag}`], {
      cwd,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    }).trim();
    return out.length > 0;
  }

  try {
    execFileSync("git", ["rev-parse", "-q", "--verify", `refs/tags/${tag}`], {
      cwd,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });
    return true;
  } catch {
    return false;
  }
}

/**
 * Inspect package files, npm registry state, git remote tags, and changelog.
 * @param {{ cwd?: string, remote?: string }} [opts]
 */
export function inspectRepoRelease({ cwd = process.cwd(), remote = "origin" } = {}) {
  const pkgPath = path.join(cwd, "package.json");
  const pkg = JSON.parse(fs.readFileSync(pkgPath, "utf8"));
  const name = String(pkg.name || "");
  const version = String(pkg.version || "");
  const tag = `v${version}`;

  let lockVersion = null;
  const lockPath = path.join(cwd, "package-lock.json");
  if (fs.existsSync(lockPath)) {
    const lockJson = JSON.parse(fs.readFileSync(lockPath, "utf8"));
    lockVersion = lockJson.version || lockJson.packages?.[""]?.version || null;
  }

  const changelogPath = path.join(cwd, "CHANGELOG.md");
  const changelogText = fs.existsSync(changelogPath)
    ? fs.readFileSync(changelogPath, "utf8")
    : "";
  const changelogSection = extractChangelogSection(changelogText, version);

  const publishedVersions = queryPublishedVersions(name, cwd);
  const validPublished = publishedVersions.filter((v) => parseSemver(v) !== null);
  validPublished.sort(compareSemver);
  const latestPublished =
    validPublished.length > 0 ? validPublished[validPublished.length - 1] : null;
  const isPublished = publishedVersions.includes(version);
  const tagExists = checkTagExists(tag, cwd, remote);

  const verdict = evaluateReleaseState({
    version,
    lockVersion,
    latestPublished,
    isPublished,
    tagExists,
    hasChangelog: changelogSection !== null,
  });

  return {
    name,
    version,
    tag,
    lockVersion,
    latestPublished,
    isPublished,
    tagExists,
    changelogSection,
    ...verdict,
  };
}

function parseCliArgs(argv) {
  let githubOutput = null;
  let notesOut = null;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--github-output" && i + 1 < argv.length) {
      githubOutput = argv[++i];
    } else if (argv[i] === "--notes-out" && i + 1 < argv.length) {
      notesOut = argv[++i];
    }
  }
  return { githubOutput, notesOut };
}

function runCli() {
  const { githubOutput, notesOut } = parseCliArgs(process.argv.slice(2));
  const result = inspectRepoRelease();

  if (githubOutput) {
    const lines = [
      `should_release=${result.action === "publish" ? "true" : "false"}`,
      `version=${result.version}`,
      `tag=${result.tag}`,
      `pkg_name=${result.name}`,
    ];
    fs.appendFileSync(githubOutput, `${lines.join("\n")}\n`, "utf8");
  }

  if (notesOut && result.changelogSection) {
    fs.writeFileSync(notesOut, `${result.changelogSection}\n`, "utf8");
  }

  if (result.action === "error") {
    console.error(`[release-check] ERROR: ${result.reason}`);
    process.exit(1);
  }

  console.log(`[release-check] ${result.action.toUpperCase()}: ${result.reason}`);
}

const thisFile = fileURLToPath(import.meta.url);
if (process.argv[1] && path.resolve(process.argv[1]) === thisFile) {
  runCli();
}
