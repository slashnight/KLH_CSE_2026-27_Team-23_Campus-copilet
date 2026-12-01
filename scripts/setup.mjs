/**
 * Root `npm install` postinstall setup script (Windows Native).
 * Installs frontend npm packages and Python .venv backend dependencies idempotently.
 */

import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FRONTEND_DIR = path.join(ROOT, "frontend");
const VENV_DIR = path.join(ROOT, ".venv");
const VENV_PYTHON = path.join(VENV_DIR, "Scripts", "python.exe");
const REQUIREMENTS = path.join(ROOT, "backend", "requirements.txt");
const ENV_FILE = path.join(ROOT, ".env");
const ENV_EXAMPLE = path.join(ROOT, ".env.example");

function run(cmd, args, opts = {}) {
  const isWin = process.platform === "win32";
  const bin = isWin ? "cmd.exe" : cmd;
  const binArgs = isWin ? ["/d", "/s", "/c", cmd, ...args] : args;
  const res = spawnSync(bin, binArgs, {
    stdio: "inherit",
    ...opts,
  });
  if (res.status !== 0) {
    throw new Error(`Command failed (${res.status}): ${cmd} ${args.join(" ")}`);
  }
}

function hasCommand(cmd) {
  const isWin = process.platform === "win32";
  const bin = isWin ? "cmd.exe" : cmd;
  const binArgs = isWin ? ["/d", "/s", "/c", cmd, "--version"] : ["--version"];
  const res = spawnSync(bin, binArgs, { stdio: "ignore" });
  return res.status === 0;
}

function backendDepsReady() {
  if (!fs.existsSync(VENV_PYTHON)) return false;
  const check = spawnSync(
    VENV_PYTHON,
    ["-c", "import fastapi, uvicorn, openai, pymongo, fitz, docx, openpyxl, pytest, yaml"],
    { stdio: "ignore" }
  );
  return check.status === 0;
}

function main() {
  console.log("\n=== Campus Policy Copilot — Dependency Setup ===\n");

  // 1. Create .env from .env.example if missing
  if (!fs.existsSync(ENV_FILE) && fs.existsSync(ENV_EXAMPLE)) {
    fs.copyFileSync(ENV_EXAMPLE, ENV_FILE);
    console.log("[OK] Created .env from .env.example");
  }

  // 2. Install frontend dependencies
  console.log("[1/2] Installing frontend dependencies...");
  run("npm", ["--prefix", FRONTEND_DIR, "install", "--no-audit", "--no-fund"]);

  // 3. Ensure Python .venv & backend dependencies
  if (backendDepsReady()) {
    console.log("[2/2] Backend Python .venv dependencies already installed.");
  } else {
    console.log("[2/2] Setting up Python .venv and installing backend dependencies...");
    const useUv = hasCommand("uv");
    if (!fs.existsSync(VENV_PYTHON)) {
      if (useUv) {
        run("uv", ["venv", VENV_DIR, "--python", "3.13"]);
      } else {
        run("python", ["-m", "venv", VENV_DIR]);
      }
    }
    if (useUv) {
      run("uv", ["pip", "install", "--python", VENV_PYTHON, "-r", REQUIREMENTS]);
    } else {
      execFileSync(VENV_PYTHON, ["-m", "pip", "install", "-r", REQUIREMENTS], {
        stdio: "inherit",
      });
    }
  }

  console.log("\n[DONE] All dependencies are ready!");
  console.log("Run `npm start` or `npm run dev` to launch the live app.\n");
}

try {
  main();
} catch (err) {
  console.error("\n[ERROR] Setup failed:", err instanceof Error ? err.message : err);
  process.exit(1);
}
