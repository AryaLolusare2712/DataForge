import { spawnSync } from "node:child_process";

const args = process.argv.slice(2);
if (args.length === 0) {
  console.error("Usage: node scripts/run_python.mjs <script.py> [args...]");
  process.exit(1);
}

function resolvePythonCommand() {
  for (const envVar of [
    "DATAFORGE_DESKTOP_BUILD_PYTHON",
    "DATAFORGE_DESKTOP_BOOTSTRAP_PYTHON",
  ]) {
    const override = process.env[envVar]?.trim();
    if (override) {
      return [override];
    }
  }

  const candidates =
    process.platform === "win32"
      ? [["python"], ["py", "-3"], ["python3"]]
      : [["python3"], ["python"]];

  for (const candidate of candidates) {
    const [cmd, ...prefix] = candidate;
    const probe = spawnSync(cmd, [...prefix, "--version"], { stdio: "ignore" });
    if (probe.error == null && probe.status === 0) {
      return candidate;
    }
  }

  console.error("Could not find a working Python interpreter.");
  process.exit(1);
}

const [cmd, ...prefix] = resolvePythonCommand();
const result = spawnSync(cmd, [...prefix, ...args], { stdio: "inherit" });
if (result.error) {
  console.error(result.error.message);
  process.exit(1);
}
process.exit(result.status ?? 1);
