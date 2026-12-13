// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// src/hf.cpp -- `-hf org/repo[:QUANT]` and the drafter zoo (include/limbo/hf.hpp).
#include "limbo/hf.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <regex>
#include <string>
#include <vector>

#include "limbo/gguf.hpp"

namespace limbo::hf {

namespace {

// The helper huggingface_hub runs: mode, repo, argument in argv (never pasted into code); the answer is one path on
// stdout, every message on stderr (the download's progress included), the exit status 0 or 2.
constexpr const char* kHelper = R"PY(
import json, os, re, shutil, sys
mode, repo, arg = sys.argv[1], sys.argv[2], sys.argv[3]
def fail(msg):
    print("limbo -hf: " + msg, file=sys.stderr)
    sys.exit(2)
try:
    from huggingface_hub import HfApi, hf_hub_download, constants
except ImportError:
    fail("needs huggingface_hub (pip install --user huggingface_hub)")
dirs = [os.path.expanduser(d) for d in os.environ.get("LIMBO_MODEL_DIRS", "~/models").split(":") if d]
def local(name):
    base = os.path.basename(name)
    for d in dirs:
        for root, _, files in os.walk(d, followlinks=True):
            if base in files:
                return os.path.realpath(os.path.join(root, base))
    return None
idents = {}   # file -> the hash the repo holds for it now (LFS sha256, else the git blob id): what the cache names its blobs; empty offline
def listing():
    sib = err = None
    try:
        sib = HfApi().model_info(repo, files_metadata=True).siblings
    except Exception as e:
        err = e
    if sib is None:   # offline: what the cache holds, with no hashes to compare
        root = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "snapshots")
        out = {}
        for snap in sorted(os.listdir(root)) if os.path.isdir(root) else []:
            base = os.path.join(root, snap)
            for r, _, fs in os.walk(base):
                for f in fs:
                    out.setdefault(os.path.relpath(os.path.join(r, f), base), 0)
        if not out:
            fail("%s: cannot list it (%s) and the cache holds nothing of it" % (repo, type(err).__name__))
    else:
        out = {s.rfilename: (s.size or 0) for s in sib}
        for s in sib:
            # RepoSibling.lfs is a BlobLfsInfo object, not a dict.
            idents[s.rfilename] = (s.lfs.sha256 if s.lfs else s.blob_id) or ""
    if os.environ.get("LIMBO_HF_IDENTS"):   # tests: {file: hash} over what the repo said
        idents.update(json.load(open(os.environ["LIMBO_HF_IDENTS"])))
    return out
snaps = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "snapshots")
def blob_of(p):
    return os.path.basename(os.path.realpath(p))
def cached(f):
    """(the copy of f in the cache that is the repo's file now, the outdated copies). Every snapshot is looked at: a file the
    repo did not change stays in the older ones. Without the repo's hash (offline) any cached copy counts as current."""
    paths = [os.path.join(snaps, s, f) for s in (sorted(os.listdir(snaps)) if os.path.isdir(snaps) else [])]
    paths = [p for p in paths if os.path.isfile(p)]
    want = idents.get(f)
    good = [p for p in paths if not want or blob_of(p) == want]
    return (good[0] if good else None), [p for p in paths if p not in good]
def have(f, look_local):
    p = local(f) if look_local else None
    if p:
        return p
    good, old = cached(f)
    return good or (old[-1] if old else None)
def drop(p):
    """An outdated cached copy: its link, and its blob when no other snapshot links it."""
    blob = os.path.realpath(p)
    os.remove(p)
    used = any(os.path.realpath(os.path.join(r, n)) == blob for r, _, fs in os.walk(snaps) for n in fs)
    if not used and blob != p and os.path.isfile(blob):
        os.remove(blob)
    d = os.path.dirname(p)
    while d.startswith(snaps + os.sep):   # a snapshot folder that is empty now goes too
        try:
            os.rmdir(d)
        except OSError:
            break
        d = os.path.dirname(d)
    print("limbo -hf: removed the outdated copy of %s" % os.path.basename(p), file=sys.stderr)
def agree(changed, sizes):
    """Replace the outdated files? LIMBO_HF_UPDATE=yes always, =no never; otherwise ask on a terminal, and with none keep them."""
    say = os.environ.get("LIMBO_HF_UPDATE", "").lower()
    if say in ("yes", "y", "1", "on"):
        return True
    if say in ("no", "n", "0", "off"):
        return False
    gib = sum(sizes.get(f, 0) for f in changed) / 2**30
    names = ", ".join(os.path.basename(f) for f in changed)
    if not (os.isatty(0) and os.isatty(2)):
        print("limbo -hf: %s changed upstream (%.1f GiB); keeping the outdated copy (LIMBO_HF_UPDATE=yes replaces it)" % (names, gib), file=sys.stderr)
        return False
    while True:
        print("limbo -hf: %s changed upstream (%.1f GiB). Delete the old copy and fetch the new one? [y/n] " % (names, gib), end="", file=sys.stderr, flush=True)
        line = sys.stdin.readline()
        if not line:   # the terminal closed
            return False
        a = line.strip().lower()
        if a in ("y", "yes"):
            return True
        if a in ("n", "no"):
            return False
def fetch(files, sizes, look_local=True):
    got, todo, old = {}, [], []
    for f in files:
        p = local(f) if look_local else None
        if p:   # a file of the operator's own: never replaced, but said when its size is not the repo's
            if sizes.get(f) and os.path.getsize(p) != sizes[f]:
                print("limbo -hf: %s is %d bytes, the file in %s is %d: updated upstream? remove it here to fetch the new one"
                      % (p, os.path.getsize(p), repo, sizes[f]), file=sys.stderr)
            got[f] = p
            continue
        good, stale = cached(f)
        if good:
            got[f] = good
        else:
            todo.append(f)
            if stale:
                print("limbo -hf: %s changed upstream (here %s, now %s)" % (f, blob_of(stale[-1])[:10], idents[f][:10]), file=sys.stderr)
                old += [(f, p) for p in stale]
    changed = sorted({f for f, _ in old})
    if changed and not os.environ.get("LIMBO_HF_DRY") and not agree(changed, sizes):
        for f in changed:   # not replaced: the outdated copy is the one in use
            got[f] = [p for g, p in old if g == f][-1]
        todo = [f for f in todo if f not in changed]
        old = []
    if todo:
        need = sum(sizes.get(f, 0) for f in todo)
        if os.environ.get("LIMBO_HF_DRY"):
            print("limbo -hf: would download %.1f GiB from %s: %s" % (need / 2**30, repo, ", ".join(todo)), file=sys.stderr)
            sys.exit(3)
        os.makedirs(constants.HF_HUB_CACHE, exist_ok=True)
        if need + (2 << 30) > shutil.disk_usage(constants.HF_HUB_CACHE).free:
            for f, p in old:   # no room for both: the outdated copies go first
                if os.path.lexists(p) and blob_of(p) != idents.get(f):
                    drop(p)
        free = shutil.disk_usage(constants.HF_HUB_CACHE).free
        if need + (2 << 30) > free:
            fail("%s: %.1f GiB to download, %.1f GiB free on the cache's disk (2 GiB stay free)" % (repo, need / 2**30, free / 2**30))
        print("limbo -hf: downloading %d file(s), %.1f GiB, from %s" % (len(todo), need / 2**30, repo), file=sys.stderr)
    for f in todo:
        mine = [p for g, p in old if g == f and os.path.lexists(p)]
        try:
            got[f] = hf_hub_download(repo, f)
        except Exception as e:
            if not mine:
                raise
            print("limbo -hf: could not fetch the new %s (%s); using the outdated copy" % (f, type(e).__name__), file=sys.stderr)
            got[f] = mine[-1]
        if idents.get(f) and blob_of(got[f]) != idents[f]:
            print("limbo -hf: %s is not the repo's current file; using the copy that is here" % f, file=sys.stderr)
    keep = {os.path.realpath(v) for v in got.values()}
    for f, p in old:   # only once the new copy is here; never the one in use, and only what is still outdated (a download may have taken the same path)
        if os.path.lexists(p) and os.path.realpath(p) not in keep and blob_of(p) != idents.get(f):
            drop(p)
    return [got[f] for f in files]
sizes = listing()
shard = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
def sidecar(first):
    """The n-gram table of a Qwen4 repo: one file for every build, shipped as ngram/<name>.gguf, and the last shard of a build
    under another name. The one already here (BF16 before Q8_0), else the Q8_0 (half the download; LIMBO_HF_NGRAM=bf16 takes the BF16)."""
    base = os.path.basename(first)
    cands = [f for f in sizes if f.endswith(".gguf") and re.search(r"-ngram-", os.path.basename(f))]
    if not cands:
        return None
    fam = lambda f: len(os.path.commonprefix([base, os.path.basename(f)]))
    cands = [f for f in cands if fam(f) == max(fam(c) for c in cands)]
    here = [f for f in cands if have(f, True)]
    if here:
        return sorted(here, key=lambda f: "bf16" not in os.path.basename(f).lower())[0]
    want = os.environ.get("LIMBO_HF_NGRAM", "q8_0").lower()
    return sorted(cands, key=lambda f: (want not in os.path.basename(f).lower(), sizes.get(f, 0)))[0]
if mode == "model":
    skip = re.compile(r"mmproj|dflash|dspark|imatrix", re.I)
    table = re.compile(r"-(PLE|ngram)-")   # a lookup table shipped beside a model: GGUF in name, not a model
    firsts = [f for f in sizes if f.endswith(".gguf") and not skip.search(os.path.basename(f))
              and not table.search(os.path.basename(f))
              and (not shard.search(f) or shard.search(f).group(1) == "00001")]
    def stem(f):
        b = os.path.basename(f)
        return shard.sub("", b) if shard.search(b) else b[:-5]
    named = arg.endswith(".gguf")   # the file itself, by its path in the repo
    q = "" if named else arg.lower()
    if named:
        m = shard.search(arg)
        want = arg if not m else arg[:m.start()] + "-00001-of-%s.gguf" % m.group(2)
        if table.search(os.path.basename(want)):
            fail("%s is a lookup table that goes with a model, not a model" % want)
        cand = [f for f in sizes if f == want]
    elif q:
        exact = [f for f in firsts if stem(f).lower().endswith(q) or stem(f).lower().endswith(q + "-mtp")]
        cand = exact or [f for f in firsts if q in f.lower()]
        mtp = [f for f in cand if stem(f).lower().endswith("-mtp")]
        cand = mtp or cand
    else:
        cand = firsts
    if not firsts and any(f.endswith(".strata") for f in sizes):
        fail("%s holds Strata packs (.strata) and no model in GGUF; limbo reads GGUF only" % repo)
    if len(cand) > 1:
        here = [f for f in cand if have(f, True)]
        cand = here if here else cand
    if not cand:
        fail("%s has no model file%s; it holds: %s" % (repo, " ending in " + arg if arg else "", ", ".join(sorted(os.path.basename(f) for f in firsts)) or "no GGUF"))
    if len(cand) > 1:
        fail("%s holds %d model files; name one with :QUANT (%s)" % (repo, len(cand), ", ".join(sorted(stem(f) for f in cand))))
    first = cand[0]
    m = shard.search(first)
    files = [first] if not m else [first[:m.start()] + "-%05d-of-%s.gguf" % (k, m.group(2)) for k in range(1, int(m.group(2)) + 1)]
    side = None
    if m:
        # A split set can ship a shard under another name: the Engram tables of a DeepSeek-V4 build are the last shard
        # of it, shipped as its own file and linked to the shard's name. Fetch only names the repo holds or a local
        # file answers for, and never spend the download on a set with a gap in it.
        absent = [f for f in files if f not in sizes and not have(f, True)]
        if absent == files[-1:]:   # only the last shard is missing: a Qwen4 repo ships it as ngram/<name>.gguf
            side = sidecar(first)
            if side:
                print("limbo -hf: %s is the n-gram table of every build here and the last shard of this one; using it as %s"
                      % (side, os.path.basename(files[-1])), file=sys.stderr)
                absent = []
        if absent:
            names = ", ".join(os.path.basename(f) for f in absent)
            remedy = ("link the file to that name beside the other shards, or put it in LIMBO_MODEL_DIRS"
                      if len(absent) == 1 and absent[0] == files[-1] else
                      "the set is incomplete: %d of %d shards cannot be had" % (len(absent), len(files)))
            if not os.environ.get("LIMBO_HF_PARTIAL"):
                fail("%s: %s is neither in the repo nor local (%s)" % (repo, names, remedy))
            print("limbo -hf: %s is neither in the repo nor local (%s); fetching the rest" % (names, remedy),
                  file=sys.stderr)
            files = [f for f in files if f not in absent]
    if side:
        paths = fetch(files[:-1] + [side], sizes)
        link = os.path.join(os.path.dirname(paths[0]), os.path.basename(files[-1]))
        if os.path.islink(link) and not os.path.exists(link):
            os.remove(link)   # left by a table that has since moved
        if not os.path.lexists(link):
            try:
                os.symlink(paths[-1], link)
            except OSError as e:
                fail("cannot link %s as %s (%s): link it there yourself" % (paths[-1], link, e))
        print(paths[0])
    else:
        print(fetch(files, sizes)[0])
elif mode == "file":
    print(fetch([arg], sizes)[0])
elif mode == "repo":
    files = [f for f in sizes if f.endswith((".json", ".safetensors"))]
    if "config.json" not in files:
        fail("%s holds no config.json" % repo)
    paths = fetch(files, sizes, look_local=False)
    print(os.path.dirname(paths[files.index("config.json")]))
)PY";

bool valid_repo(const std::string& r) {
    static const std::regex re(R"(^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$)");
    return std::regex_match(r, re);
}

// python3 -P -c kHelper mode repo arg: stdout's last line, or false with *err.
bool helper(const char* mode, const std::string& repo, const std::string& arg, std::string* out, std::string* err) {
    int fd[2];
    if (pipe(fd) != 0) {
        if (err) *err = "-hf: pipe failed";
        return false;
    }
    const pid_t pid = fork();
    if (pid < 0) {
        close(fd[0]);
        close(fd[1]);
        if (err) *err = "-hf: fork failed";
        return false;
    }
    if (pid == 0) {
        dup2(fd[1], 1);
        close(fd[0]);
        close(fd[1]);
        std::vector<char*> av = {const_cast<char*>("python3"), const_cast<char*>("-P"), const_cast<char*>("-c"),
                                 const_cast<char*>(kHelper), const_cast<char*>(mode), const_cast<char*>(repo.c_str()),
                                 const_cast<char*>(arg.c_str()), nullptr};
        execvp("python3", av.data());
        std::fprintf(stderr, "limbo -hf: cannot run python3\n");
        _exit(127);
    }
    close(fd[1]);
    std::string text;
    char buf[4096];
    for (ssize_t n; (n = read(fd[0], buf, sizeof buf)) > 0;) text.append(buf, size_t(n));
    close(fd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
    const size_t nl = text.rfind('\n');
    const std::string last = nl == std::string::npos ? text : text.substr(nl + 1);
    if (WIFEXITED(st) && WEXITSTATUS(st) == 3) {
        if (err) *err = "-hf " + repo + ": LIMBO_HF_DRY is set, nothing downloaded";
        return false;
    }
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0 || last.empty()) {
        if (err) *err = "-hf " + repo + ": the lookup failed (its message is above)";
        return false;
    }
    *out = last;
    return true;
}

// What the zoo knows, by architecture and geometry (0: any). A fine-tune keeps its base model's geometry.
struct Entry {
    const char* arch;
    int64_t n_embd;
    int64_t n_vocab;
    const char* kind;
    const char* repo;
    const char* file;   // nullptr: the whole repo (a safetensors drafter); "a|b|c": the same drafter in quants, best first
    const char* base;   // the model it was trained against, for the log
};
constexpr Entry kZoo[] = {
    {"qwen35moe", 2048, 248320, "dflash", "incoai/Qwen3.6-35B-A3B-DFlash2", nullptr, "Qwen3.6-35B-A3B"},
    {"qwen35", 5120, 248320, "dflash", "Anbeeld/Qwen3.8-27B-DFlash2-GGUF",
     "Qwen3.8-27B-DFlash2-Q6_K.gguf|Qwen3.8-27B-DFlash2-Q4_K_M.gguf|Qwen3.8-27B-DFlash2-Q2_K.gguf", "Qwen3.8-27B"},
    {"inkling2_loop", 0, 0, "dspark", "unsloth/Inkling-2-Mini-GGUF", "dspark-Inkling-2-Mini-Q8_0.gguf", "Inkling-2-Mini"},
};

}  // namespace

bool model(const std::string& spec, std::string* path, std::string* err) {
    const std::string s = spec.rfind("hf://", 0) == 0 ? spec.substr(5) : spec;
    // org/repo[:QUANT], or org/repo/path/file.gguf (a :QUANT after a named file adds nothing)
    const size_t slash = s.find('/'), after = slash == std::string::npos ? slash : s.find('/', slash + 1);
    const bool named = after != std::string::npos;
    const size_t c = s.find(':', named ? after : 0);
    const std::string repo = s.substr(0, named ? after : c);
    const std::string pick = named ? s.substr(after + 1, c == std::string::npos ? c : c - after - 1)
                                   : c == std::string::npos ? std::string() : s.substr(c + 1);
    static const std::regex qre(R"(^[A-Za-z0-9._-]*$)");
    static const std::regex fre(R"(^([A-Za-z0-9._-]+/)*[A-Za-z0-9._-]+\.gguf$)");
    if (!valid_repo(repo) || !std::regex_match(pick, named ? fre : qre)) {
        if (err) *err = "-hf takes org/repo[:QUANT] or org/repo/file.gguf, not " + spec;
        return false;
    }
    return helper("model", repo, pick, path, err);
}

bool file(const std::string& repo, const std::string& name, std::string* path, std::string* err) {
    if (!valid_repo(repo)) {
        if (err) *err = "not a repo: " + repo;
        return false;
    }
    return helper("file", repo, name, path, err);
}

bool repo_dir(const std::string& repo, std::string* path, std::string* err) {
    if (!valid_repo(repo)) {
        if (err) *err = "not a repo: " + repo;
        return false;
    }
    return helper("repo", repo, "", path, err);
}

bool zoo(const gguf::File& f, Drafter* d, std::string* err) {
    *d = {};
    const std::string arch(f.arch());
    const int64_t n_embd = f.get_int(arch + ".embedding_length").value_or(0);
    const auto* toks = f.get_str_array("tokenizer.ggml.tokens");
    const int64_t n_vocab = toks ? int64_t(toks->size()) : 0;
    for (const Entry& e : kZoo) {
        if (arch != e.arch || (e.n_embd && e.n_embd != n_embd) || (e.n_vocab && e.n_vocab != n_vocab)) continue;
        std::vector<std::string> paths;
        if (!e.file) {
            std::string p;
            if (!repo_dir(e.repo, &p, err)) return false;
            paths.push_back(p);
        } else {   // every quant listed: the backend picks the best one beside the target (a file that cannot be had is left out)
            const std::string list = e.file;
            for (size_t a = 0; a <= list.size();) {
                size_t b = list.find('|', a);
                if (b == std::string::npos) b = list.size();
                std::string p, ferr;
                if (b > a && file(e.repo, list.substr(a, b - a), &p, &ferr)) paths.push_back(p);
                else if (b > a && err) *err = ferr;
                a = b + 1;
            }
            if (paths.empty()) return false;
        }
        d->kind = e.kind;
        d->path = paths[0];
        d->alts.assign(paths.begin() + 1, paths.end());
        d->from = std::string(e.repo) + " (" + e.base + "'s " + e.kind + " drafter, " + std::to_string(paths.size()) + " quant" +
                  (paths.size() > 1 ? "s" : "") + ")";
        return true;
    }
    return true;
}

}  // namespace limbo::hf
