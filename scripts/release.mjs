import { execFileSync } from "node:child_process";
import { inspectRepoRelease } from "./release-check.mjs";

function git(args, cwd) {
  return execFileSync("git", args, {
    cwd,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  }).trim();
}

function runInherit(cmd, args, cwd) {
  execFileSync(cmd, args, {
    cwd,
    stdio: "inherit",
  });
}

function main() {
  const dryRun = process.argv.includes("--dry-run");
  const cwd = process.cwd();

  const branch = git(["rev-parse", "--abbrev-ref", "HEAD"], cwd);
  if (branch !== "main") {
    console.error(`[release] ERROR: Must release from "main" branch (currently on "${branch}").`);
    process.exit(1);
  }

  const dirty = git(["status", "--porcelain"], cwd);
  if (dirty.length > 0) {
    console.error("[release] ERROR: Working tree is not clean. Commit or stash changes first.");
    process.exit(1);
  }

  console.log("[release] Fetching origin/main and tags...");
  runInherit("git", ["fetch", "origin", "main", "--tags"], cwd);

  const localSha = git(["rev-parse", "HEAD"], cwd);
  const remoteSha = git(["rev-parse", "origin/main"], cwd);
  if (localSha !== remoteSha) {
    console.error(
      `[release] ERROR: Local main (${localSha.slice(0, 7)}) does not match origin/main (${remoteSha.slice(0, 7)}). Push or pull first.`,
    );
    process.exit(1);
  }

  const state = inspectRepoRelease({ cwd, remote: "origin" });
  if (state.action === "skip") {
    console.log(`[release] SKIP: ${state.reason}`);
    process.exit(0);
  }
  if (state.action === "error") {
    console.error(`[release] ERROR: ${state.reason}`);
    process.exit(1);
  }

  console.log(`[release] Running full test + build gate for ${state.name}@${state.version}...`);
  runInherit("npm", ["test"], cwd);

  console.log("[release] Verifying npm tarball contents...");
  runInherit("npm", ["pack", "--dry-run"], cwd);

  if (dryRun) {
    console.log(`[release] DRY RUN passed for ${state.name}@${state.version}.`);
    console.log("[release] Would run: npm publish --access public");
    console.log(
      `[release] Would then tag & push: git tag -a ${state.tag} -m "Release ${state.tag}" && git push origin refs/tags/${state.tag}`,
    );
    process.exit(0);
  }

  console.log(`[release] Publishing ${state.name}@${state.version} to npm (2FA interactive)...`);
  runInherit("npm", ["publish", "--access", "public"], cwd);

  console.log(`[release] Creating and pushing annotated tag ${state.tag}...`);
  runInherit("git", ["tag", "-a", state.tag, "-m", `Release ${state.tag}`], cwd);
  runInherit("git", ["push", "origin", `refs/tags/${state.tag}`], cwd);

  console.log(`[release] Released ${state.name}@${state.version} and pushed tag ${state.tag}.`);
}

main();
