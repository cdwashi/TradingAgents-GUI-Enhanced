#!/usr/bin/env bash
# Mirror TheLocalLab's updates into this fork. Upstream is READ-ONLY: this
# script only fetches from it (anonymously) and never pushes, comments, or
# opens anything there.
#
# What it does:
#   1. Fetches TheLocalLab main. Stops if there is nothing new.
#   2. Merges it into a copy of our main on the branch `sync/upstream`.
#   3. Runs the full test suite (pins the thinkorswim numbers, the Options
#      Analyst, the swing toolkit...).
#   4. Pushes `sync/upstream` to OUR repo and opens or updates one pull request
#      into OUR main, describing what changed and whether the tests passed.
#      A merge conflict opens an issue in OUR repo instead.
#   5. Notes new TauricResearch releases (watch only: 1.x is a rewrite).
#
# Modes:
#   CI (GitHub Actions): GH_TOKEN + GITHUB_REPOSITORY set -> does everything.
#   Local:  scripts/upstream_sync.sh --dry-run  -> steps 1-3 only, prints a report.
set -euo pipefail

UPSTREAM_URL="${UPSTREAM_URL_OVERRIDE:-https://github.com/TheLocalLab/TradingAgents-GUI.git}"  # override only for testing
UPSTREAM_BRANCH="main"
TAURIC_URL="https://github.com/TauricResearch/TradingAgents.git"
BASE="main"
BRANCH="sync/upstream"
REPO="${GITHUB_REPOSITORY:-cdwashi/TradingAgents-GUI-Enhanced}"
DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1
if [[ -z "${GH_TOKEN:-}" ]]; then DRY_RUN=1; fi

# Our own files, i.e. where an upstream change deserves a closer look.
FORK_FILES_RE='options|swing|olares|upstream_sync|tradingagents/graph/setup.py|market_analyst.py|portfolio_manager.py|schemas.py|gui/app.py|gui/templates/index.html'

log() { printf '\n== %s\n' "$*"; }
# Issues are optional (GitHub disables them on forks by default): never let a
# failed issue post stop the sync.
open_issue() { api "repos/$REPO/issues" -f title="$1" -f body="$2" >/dev/null 2>&1 \
  && echo "opened issue: $1" || echo "could not open issue (Issues disabled?): $1"; }
api() { gh api -H "Accept: application/vnd.github+json" "$@"; }

log "Fetching TheLocalLab (read-only)"
git remote remove tll-upstream 2>/dev/null || true
git remote add tll-upstream "$UPSTREAM_URL"
git remote set-url --push tll-upstream DISABLED   # belt and braces: never push upstream
git fetch --quiet --no-tags tll-upstream "$UPSTREAM_BRANCH"
UP="tll-upstream/$UPSTREAM_BRANCH"
UP_SHA=$(git rev-parse --short "$UP")

git fetch --quiet origin "$BASE"
NEW=$(git rev-list --count "origin/$BASE..$UP")
log "Upstream $UP_SHA: $NEW commit(s) not yet in $BASE"

tauric_note=""
LATEST_TAURIC=$(git ls-remote --tags "$TAURIC_URL" 2>/dev/null | grep -v '\^{}' | awk -F/ '{print $3}' | sort -V | tail -1 || true)
[[ -n "$LATEST_TAURIC" ]] && tauric_note="Latest TauricResearch release: $LATEST_TAURIC (watch only)."

if [[ "$DRY_RUN" == 0 && -n "$LATEST_TAURIC" ]]; then
  title="Tauric released $LATEST_TAURIC (watch only)"
  seen=$(api "search/issues?q=repo:$REPO+in:title+%22$LATEST_TAURIC%22+type:issue" --jq '.total_count' || echo 1)
  if [[ "$seen" == "0" ]]; then
    open_issue "$title" "TauricResearch published \`$LATEST_TAURIC\`.

Their 1.x line is a TypeScript rewrite that can't be merged into this fork, so this is just a heads-up. Ask Claude to look at the release notes for ideas worth porting by hand."
  fi
fi

if [[ "$NEW" == 0 ]]; then
  echo "Nothing new from TheLocalLab. $tauric_note"
  exit 0
fi

COMMITS=$(git log --no-merges --format='%h %ad %s' --date=short "origin/$BASE..$UP" | head -60)
CHANGED=$(git diff --name-only "origin/$BASE...$UP")
TOUCHES_FORK=$(echo "$CHANGED" | grep -E "$FORK_FILES_RE" || true)

log "Merging into $BRANCH"
START_REF=$(git symbolic-ref --quiet --short HEAD || git rev-parse HEAD)
git checkout --quiet -B "$BRANCH" "origin/$BASE"
# Bot identity for this one merge only; the clone's git config is untouched.
BOT=(-c "user.name=github-actions[bot]" -c "user.email=41898282+github-actions[bot]@users.noreply.github.com")
if ! git "${BOT[@]}" merge --no-ff --no-edit -m "Mirror TheLocalLab main ($UP_SHA)" "$UP" >/tmp/merge.log 2>&1; then
  CONFLICTS=$(git diff --name-only --diff-filter=U)
  git merge --abort
  git checkout --quiet "$START_REF"
  echo "Merge conflict in:"; echo "$CONFLICTS"
  if [[ "$DRY_RUN" == 0 ]]; then
    title="Upstream sync needs a hand: conflict with TheLocalLab $UP_SHA"
    open=$(api "repos/$REPO/issues?state=open&per_page=100" --jq "[.[] | select(.title == \"$title\")] | length" 2>/dev/null || echo 0)
    if [[ "$open" == "0" ]]; then
      open_issue "$title" "The weekly sync could not merge TheLocalLab's latest main automatically. Nothing was changed in this repo.

Conflicting files:
\`\`\`
$CONFLICTS
\`\`\`

New upstream commits:
\`\`\`
$COMMITS
\`\`\`

Ask Claude to resolve it (\"resolve the upstream sync conflict\")."
    fi
  fi
  # Fail the run on purpose: GitHub emails the repo owner about failed runs.
  [[ "$DRY_RUN" == 0 ]] && exit 1
  exit 0
fi

log "Running tests"
TEST_STATUS="passed"
if [[ "${SKIP_TESTS:-0}" == 1 ]]; then
  TEST_STATUS="skipped"; TEST_SUMMARY="(tests skipped)"
else
  python -m pip install --quiet -e . pytest >/tmp/pip.log 2>&1 || { tail -20 /tmp/pip.log; TEST_STATUS="failed"; }
  set +e
  python -m pytest -q tests >/tmp/pytest.log 2>&1
  rc=$?
  set -e
  [[ $rc != 0 ]] && TEST_STATUS="failed"
  TEST_SUMMARY=$(grep -E "passed|failed|error" /tmp/pytest.log | tail -15)
fi
echo "Tests: $TEST_STATUS"; echo "$TEST_SUMMARY"

if [[ "$DRY_RUN" == 1 ]]; then
  log "Dry run: nothing pushed"
  echo "New upstream commits:"; echo "$COMMITS"
  echo "Upstream changes to files this fork customises:"; echo "${TOUCHES_FORK:-(none)}"
  git checkout --quiet "$START_REF"
  exit 0
fi

git push --quiet --force origin "$BRANCH"   # bot-owned branch, rebuilt each run

case "$TEST_STATUS" in passed) icon="✅";; skipped) icon="⚠️";; *) icon="❌";; esac
BODY=$(cat <<EOF
Weekly mirror of TheLocalLab main (\`$UP_SHA\`), merged with this fork's main. $NEW new upstream commit(s).

**Tests: $icon $TEST_STATUS**
\`\`\`
$TEST_SUMMARY
\`\`\`

**Upstream commits**
\`\`\`
$COMMITS
\`\`\`

**Upstream changes to files this fork customises** (worth a look before merging):
\`\`\`
${TOUCHES_FORK:-(none)}
\`\`\`

**Next step:** if the tests passed, press *Merge*, then ask Claude to promote it to Olares. If they failed, ask Claude to look at this PR.

$tauric_note

_This PR lives only in this repo. Nothing was sent to TheLocalLab._
EOF
)

# Explicit repo + base: this repo is a GitHub fork, and a bare `gh pr create`
# would target the parent (TheLocalLab). Never let that happen.
OWNER="${REPO%%/*}"
existing=$(api "repos/$REPO/pulls?state=open&head=$OWNER:$BRANCH&base=$BASE" --jq '.[0].number // empty')
if [[ -n "$existing" ]]; then
  api -X PATCH "repos/$REPO/pulls/$existing" -f title="Mirror TheLocalLab updates ($UP_SHA)" -f body="$BODY" >/dev/null
  echo "Updated PR #$existing in $REPO"
else
  out=$(api "repos/$REPO/pulls" -f title="Mirror TheLocalLab updates ($UP_SHA)" \
        -f head="$BRANCH" -f base="$BASE" -f body="$BODY" \
        --jq '[.number, .base.repo.full_name] | @tsv')
  num=$(cut -f1 <<<"$out"); base_repo=$(cut -f2 <<<"$out")
  if [[ "$base_repo" != "$REPO" ]]; then
    echo "SAFETY STOP: PR #$num reports base repo $base_repo, expected $REPO" >&2
    exit 1
  fi
  echo "Opened PR #$num in $REPO"
fi
