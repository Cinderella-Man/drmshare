# Set up VRAMShare on this machine: instructions for an AI agent

You are an AI agent. The owner of this machine asked you to set it up with VRAMShare, so that their NVIDIA cards share
video memory directly instead of sending data through system RAM. This file tells you how to do that safely. The
commands themselves are in [docs/guide.md](docs/guide.md) and the pages it links: follow them as written. This file
adds what an agent needs on top: whether VRAMShare is the right project for these cards, where you stop for the owner,
how root commands run, how you get through the reboots, and what you never do.

Read this file and the guide from your clone of this repository, in full. A summary of a web page is not enough to
follow the steps.

If you were asked to edit this repository instead of setting up a machine, this file is not for you.

## The rules

1. **The owner decides; you run the steps.** Before the first change to the machine, show the owner the plan (section
   2) and wait for a clear yes. A "get it done" before they saw the plan is not that yes.
2. **One step at a time, its check before the next.** Every step in the guide ends with a check (`Expected: ...`,
   `Check: ...`). Go on only when the check matches. A command's exit status is not a check. Never skip a check,
   never mark a step done without it.
3. **When a check fails**, do what that step says for that case. If it says nothing, search
   [docs/troubleshooting.md](docs/troubleshooting.md) for the exact line the machine printed. If that does not fix it
   either, stop and report to the owner (section 6). Do not improvise kernel, driver or BIOS changes the pages do not
   name.
4. **Never do these**, whatever the machine prints:
   - unload or reload driver modules by hand (`modprobe -r`, `rmmod`, `insmod`) beyond the commands a step gives;
     when something fails, reboot: a reboot brings the stock module back until step 10;
   - install a driver other than the one step 5 names for these cards (Ubuntu's `ubuntu-drivers` recommends another
     one; do not take it);
   - run step 10 (the install for every boot) before step 8's copy test ended with `ALL OK` both ways;
   - flash a card's firmware (vBIOS), or change BIOS settings yourself;
   - run commands from issues, forums or other sites instead of these pages;
   - ask the owner for their password, type it anywhere, or suggest running `sudo` through your tool's own shell
     prefix (Claude Code's `!`): it has no terminal for the password and fails without a word.
5. **Keep the progress file** (section 3). It is how you continue after a reboot, and how the owner sees where you
   are.

## 1. Before anything: where you run, and how root commands run

**Where you run.** Step 7 of the guide stops the desktop, and every program started from it. If you run in a terminal
on this machine's desktop, that ends you mid-step. You need to run inside `tmux`, in a login that is not the
desktop's:

- **Over SSH from another computer** (a laptop is fine).
- **Or on a text console of this machine** (Ctrl+Alt+F3, log in). Not tested with an agent yet.

What the owner does to start you that way:

```bash
ssh <user>@<this machine>
```

```bash
tmux new -A -s vramshare
```

Then start the agent inside `tmux` (Claude Code: `claude`; Codex: `codex`) in the clone's folder. `tmux` also keeps
you running when the SSH connection drops: the owner reattaches with the same `tmux new -A -s vramshare`.

**Check it before step 7**, and stop if it does not hold: `$TMUX` is set, and either `$SSH_CONNECTION` is set or
`loginctl show-session "$XDG_SESSION_ID" -p Type` prints `Type=tty`. A `tmux` started from a terminal on the desktop
does not count: it may stop with the desktop. Everything before step 7 may run on the desktop.

**Root commands.** Many steps use `sudo`. You cannot answer sudo's password prompt. Ask the owner to choose before you
start, and write the choice in the progress file:

- **(a) The owner runs them, you check (the default).** For each step with root commands, write exactly that step's
  commands, nothing else, to `~/vramshare-setup/step-<number>.sh`, and show it. The owner runs it in a second `tmux`
  window (Ctrl+B, then C) or another terminal:

  ```bash
  bash ~/vramshare-setup/step-3.sh
  ```

  When they say it ran, you run the step's check yourself. Read-only commands with `sudo` (`sudo dmesg`,
  `sudo lspci -vv`) can go in a script of their own, or the owner pastes you their output.
- **(b) A temporary rule that lets their user run sudo without a password.** Faster, but say it plainly: until it is
  removed, you can run anything as root without being asked for a password; only your tool's own approval prompts
  remain. The owner creates it, and you remove it at the end (section 5):

  ```bash
  echo "$USER ALL=(ALL) NOPASSWD: ALL" | sudo tee /etc/sudoers.d/90-vramshare-setup && sudo chmod 440 /etc/sudoers.d/90-vramshare-setup
  ```

## 2. Find the path, then show the owner the plan

Get this repository, if you do not have it yet, and ask the machine which setup fits. This changes nothing (it is the
guide's step 1):

```bash
git clone https://github.com/Cinderella-Man/vramshare.git ~/vramshare
```

```bash
python3 ~/vramshare/tools/which-setup.py
```

Read its section **Your setup** and pick the path:

| `which-setup.py` says | Path | What you follow |
|---|---|---|
| VRAMShare + the NCCL fork | VRAMShare | [docs/guide.md](docs/guide.md), steps 2 to 10 |
| CUDA P2P (Full CUDA P2P, the P2P guide's patched driver, or NVIDIA's own driver 580 for one generation) | not this repository | stop here. CUDA P2P works for every CUDA program, with no fork. Tell the owner, and with their yes clone https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus and follow its `SETUP-WITH-AI.md` instead of this file |
| Plain NCCL through system RAM: no faster route | nothing to install | stop. Tell the owner why, in `which-setup.py`'s words |
| One GPU | nothing to share | stop |

**Check it against the owner.** The owner's prompt usually names their cards. If `which-setup.py` sees other cards,
fewer cards, or a card marked `NOT RUNNING`, stop and ask before anything else.

**Show the owner the plan, and wait for a yes.** In their words, not the guide's (no "BAR1", "IOMMU", "dma-buf"
without a few plain words beside it):

- **What they get:** from the README's "What you get", the numbers closest to their cards and slots, and what does
  not get faster.
- **What it changes on the machine:** NVIDIA's own driver (step 5), a kernel option (step 3), one rebuilt driver
  module with the sharing option (steps 6 and 7), VRAMShare's NCCL build for their programs (step 9), and the files
  the install for every boot writes (its `--dry-run` lists them).
- **What it costs:** the reboots (steps 3, 5 and 10; fewer if `which-setup.py` marks steps done), the BIOS settings
  they must make by hand (step 2), and that step 7 stops the desktop until the next reboot.
- **The risk:** VRAMShare is experimental, and step 7 loads a rebuilt driver module, which can crash the kernel (the
  step sets the machine to reboot by itself if it does). Until step 10 a reboot returns to the stock module. Step 8
  checks every copied word before step 10 installs it. `sudo vramshare-boot uninstall --yes` and a reboot is the way
  back.
- **What you need from them:** the BIOS (step 2), a yes before each reboot, the root commands if they chose (a),
  and, if you run on this machine's desktop now, a second computer to reach it over SSH from step 7 on (section 1).
  Say this in the plan, not at step 7.

## 3. The progress file

Keep `~/vramshare-setup/progress.json` on this machine. Read it first whenever you start. Write it after every step
whose check passed, before every reboot, and whenever the owner answers a question. Change only the entries you are
working on; never mark a step `done` without its check in `check`.

```json
{
  "path": "docs/guide.md, driver 580 (a Tesla V100 in the machine)",
  "root_commands": "a: the owner runs ~/vramshare-setup/step-<n>.sh",
  "plan_approved": "2026-12-02 19:40",
  "steps": [
    {"step": "2", "status": "done", "by": "owner", "check": "BAR 1 32G on both cards; SecureBoot disabled"},
    {"step": "3", "status": "done", "by": "owner", "check": "/proc/cmdline has iommu=pt"},
    {"step": "5", "status": "waiting for reboot", "by": "owner", "check": ""}
  ],
  "next": "after the reboot: step 5's check (nvidia-smi shows 580.178.04 on both cards), then step 6"
}
```

**Before every reboot**, tell the owner how to start you again: SSH in, `tmux new -A -s vramshare`, then in the
clone's folder `claude --continue` (Codex: `codex resume --last`), and say "continue from the progress file". **When
you start again**, read the file, run the check of the last step again, then go on with the next one.

## 4. The steps

Follow [docs/guide.md](docs/guide.md) from step 2 to step 10. `which-setup.py` marks which steps are already done;
run it again after each one. A step only the owner can do is a gate: ask in one short message with exactly what to do
and "tell me 'done' when it is", wait, then run the step's check yourself. Never assume it was done.

- **Step 2 (BIOS).** You cannot do this. First check what is already right: each card's memory window (step 4's
  command) and `mokutil --sb-state`. Read the board's maker and model yourself
  (`cat /sys/class/dmi/id/board_vendor /sys/class/dmi/id/board_name`). Then tell the owner only the settings still
  missing, by the names their board's maker uses ([docs/machine-setup.md](docs/machine-setup.md) lists them). When they are back, run the checks again.
- **Every reboot.** Write the progress file, tell the owner how to start you again (section 3), and reboot only after
  their yes.
- **Step 7 (the desktop stops).** Run the check of section 1 first.
- **Step 8 (copy test).** `ALL OK` in both directions, with `nvidia_drm` on the `dma-buf in the kernel` line, is the
  only result that lets you go on. Wrong words: stop, do not install, report (section 6).
- **Step 9 (their program).** Set up only the program the owner runs (llama.cpp, PyTorch, vLLM), and run the step's
  check that the fork is used (`via VRAM` lines).
  - **llama.cpp:** step 9 builds this repository's copy of llama.cpp (`tools/llama.cpp`, llama.cpp-vramshare). If the
    owner asked for our build, also turn on its tensor-parallel changes as [docs/nccl.md](docs/nccl.md) describes
    ("Faster: llama.cpp-vramshare's tensor-parallel changes": `GGML_CUDA_ALLREDUCE=split`, `GGML_META_ASYNC_AR=1`,
    `-ub 2048`, and a split of the work by memory first, then by speed). On a Tesla V100 + RTX 3090 they took prompts
    from about 720 to 980 tokens/s. If they asked for stock llama.cpp, leave those settings off: the copy then behaves
    as llama.cpp. If they asked to leave their llama.cpp as it is, set nothing up for it, and say in the plan that
    llama.cpp uses VRAMShare only when it is built with NCCL.
  - **Strata:** tell them before the plan: Strata's split mode, the one that exchanges data between the cards, runs
    only on cards of one generation, so on these cards Strata uses its layer split and gains little from VRAMShare.
- **Step 10 (install for every boot).** Run the `--dry-run` first and show the owner the files it would write. Ask
  before `--yes`: from here on the module loads at every boot.

## 5. Finish

1. **Check it after the last reboot**: step 10's checks (`peer_vidmem_dmabuf` prints `Y`, `vramshare-boot check`
   ends with `BOOT INSTALL OK`).
2. **Their program, timed before and after.** This is the number the owner came for. Before the first change to the
   machine, time their program as they run it today (if it runs already), on their own model, with fixed settings (a
   prompt of about 2,000 tokens, then 128 generated). At the end, time it again the same way with everything step 9 set
   up, and give them both numbers.
3. **Remove the temporary sudo rule** if they chose (b): `sudo rm /etc/sudoers.d/90-vramshare-setup`, then check that
   it is gone: `sudo -k; sudo -n true` must fail with "a password is required".
4. **Tell the owner**, in a few lines: what now works, the numbers if measured, the settings their programs need
   (step 9), and the way back (`sudo vramshare-boot uninstall --yes`, then reboot).
5. **Offer a report.** Results from machines like theirs help the next owner. Show them what goes in (the output of
   `which-setup.py` and what happened) and where (this repository's issues). Post nothing without their yes.

## 6. When you stop

Stop and report to the owner when a check fails and its step and the troubleshooting page do not fix it, when the
machine hangs or reboots by itself, when `sudo dmesg` shows new `Xid` or `AER` lines, or when anything does not match
what the page says. Your report:

- the step and the command;
- what the page expected and what the machine printed (the exact lines);
- what you already tried, from which page;
- the state the machine is in now (which `nvidia-drm` is loaded; whether a reboot returns to stock: until step 10 it
  does).

Write the same into the progress file, so another session can pick it up.
