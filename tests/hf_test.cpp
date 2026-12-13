// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
// tests/hf_test.cpp — `-hf org/repo:QUANT` against a made-up Hugging Face cache (offline, nothing is downloaded).
//
// The case it pins: a Qwen4 repo ships the n-gram table as its own file, ngram/<name>.gguf, and a build's second shard has
// to carry the name -00002-of-00002.gguf beside the first. The resolver links the table under that name, takes the one
// that is already here (BF16 before Q8_0), and leaves a repo without a table failing as before.
#include "limbo/check.hpp"
#include "limbo/hf.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

namespace {

void touch(const fs::path& p, const std::string& body) {
    fs::create_directories(p.parent_path());
    std::ofstream(p, std::ios::binary) << body;
}

// A repo with one snapshot in the cache: the given files, a few bytes each.
void make_repo(const fs::path& hub, const std::string& dir, std::initializer_list<const char*> files) {
    const fs::path r = hub / dir;
    fs::create_directories(r / "refs");
    std::ofstream(r / "refs" / "main") << "abc123";
    for (const char* f : files) touch(r / "snapshots" / "abc123" / f, f);
}

}  // namespace

int main() {
    const fs::path root = limbo::test::tmp_dir("hf");
    const fs::path hub = root / "hub";
    fs::remove_all(hub);
    fs::create_directories(root / "no-models");
    setenv("HF_HUB_CACHE", hub.c_str(), 1);
    setenv("HF_HUB_OFFLINE", "1", 1);
    setenv("LIMBO_MODEL_DIRS", (root / "no-models").c_str(), 1);
    unsetenv("LIMBO_HF_PARTIAL");
    unsetenv("LIMBO_HF_NGRAM");

    const std::string first = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf";
    const std::string second = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf";
    const char* repo = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF";
    const std::string dir = "models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF";
    const fs::path snap = hub / dir / "snapshots" / "abc123";

    std::string path, err;
    {
        make_repo(hub, dir, {first.c_str(), "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"});
        const bool ok = limbo::hf::model(std::string(repo) + ":IQ2_S", &path, &err);
        if (!ok && err.find("huggingface_hub") != std::string::npos) {
            std::printf("--   huggingface_hub is not installed: skipped\n");
            {   // Hugging Face returns RepoSibling.lfs as a BlobLfsInfo object, not a dict.
        const fs::path fake = root / "fake-python";
        const fs::path pkg = fake / "huggingface_hub";
        const std::string h(64, 'c');
        touch(pkg / "constants.py", "import os\\nHF_HUB_CACHE = os.environ['HF_HUB_CACHE']\\n");
        touch(pkg / "__init__.py", R"PY(
from types import SimpleNamespace
class HfApi:
    def model_info(self, repo, files_metadata=False):
        assert files_metadata
        sibling = SimpleNamespace(rfilename="chk-Q4_K_M.gguf", size=7, blob_id=None,
                                  lfs=SimpleNamespace(sha256="cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"))
        return SimpleNamespace(siblings=[sibling])
def hf_hub_download(*args, **kwargs):
    raise AssertionError("a matching cached LFS blob must not be downloaded")
)PY");
        const std::string dir3 = "models--fresh-lfs--chk-GGUF";
        const fs::path r = hub / dir3;
        fs::create_directories(r / "refs");
        fs::create_directories(r / "snapshots" / "abc123");
        std::ofstream(r / "refs" / "main") << "abc123";
        touch(r / "blobs" / h, "weights");
        fs::create_symlink(fs::path("../../blobs") / h, r / "snapshots" / "abc123" / "chk-Q4_K_M.gguf");
        const char* old_pythonpath = std::getenv("PYTHONPATH");
        const std::string saved_pythonpath = old_pythonpath ? old_pythonpath : "";
        setenv("PYTHONPATH", fake.c_str(), 1);
        const bool ok = limbo::hf::model("fresh-lfs/chk-GGUF:Q4_K_M", &path, &err);
        if (old_pythonpath) setenv("PYTHONPATH", saved_pythonpath.c_str(), 1);
        else unsetenv("PYTHONPATH");
        CHECK(ok && fs::path(path).filename() == "chk-Q4_K_M.gguf",
              "RepoSibling LFS metadata objects expose sha256 as an attribute and match the cached blob");
    }
    return limbo::test::finish("hf");
        }
        CHECK(ok, "a Qwen4 build whose second shard is the n-gram table resolves");
        CHECK(ok && fs::path(path).filename() == first, "the answer is the first shard");
        CHECK(fs::is_symlink(snap / second), "the table is linked as the second shard, beside the first");
        CHECK(fs::exists(snap / second) && fs::read_symlink(snap / second).filename() == "Qwen4-35B-A3B-ngram-Q8_0.gguf",
              "the link points at the Q8_0 table when that is the one here");
    }
    {
        const bool ok = limbo::hf::model(std::string(repo) + ":IQ2_S", &path, &err);
        CHECK(ok && fs::is_symlink(snap / second), "a second start finds the link and resolves again");
    }
    {
        fs::remove(snap / second);
        touch(snap / "ngram" / "Qwen4-35B-A3B-ngram-BF16.gguf", "bf16");
        const bool ok = limbo::hf::model(std::string(repo) + ":IQ2_S", &path, &err);
        CHECK(ok && fs::exists(snap / second) && fs::read_symlink(snap / second).filename() == "Qwen4-35B-A3B-ngram-BF16.gguf",
              "with both tables here the BF16 one is taken");
    }
    {
        const bool ok = limbo::hf::model(std::string(repo), &path, &err);
        CHECK(ok && fs::path(path).filename() == first, "a table is not offered as a model when no :QUANT is given");
    }
    {
        make_repo(hub, "models--someone--plain-GGUF", {"plain-Q4_K_M-00001-of-00002.gguf"});
        const bool ok = limbo::hf::model("someone/plain-GGUF:Q4_K_M", &path, &err);
        CHECK(!ok && err.find("the lookup failed") != std::string::npos,
              "a split set with a gap and no table still fails (the helper's message goes to stderr, above)");
    }
    {   // the cache names a blob by the repo's hash for the file: the same name is current, another is outdated
        const std::string dir2 = "models--fresh--chk-GGUF";
        const std::string h1(64, 'a'), h2(64, 'b');
        const fs::path r = hub / dir2;
        fs::create_directories(r / "refs");
        fs::create_directories(r / "snapshots" / "abc123");
        std::ofstream(r / "refs" / "main") << "abc123";
        touch(r / "blobs" / h1, "weights");
        fs::create_symlink(fs::path("../../blobs") / h1, r / "snapshots" / "abc123" / "chk-Q4_K_M.gguf");
        const fs::path idents = root / "idents.json";
        setenv("LIMBO_HF_IDENTS", idents.c_str(), 1);

        touch(idents, "{\"chk-Q4_K_M.gguf\": \"" + h1 + "\"}");
        bool ok = limbo::hf::model("fresh/chk-GGUF:Q4_K_M", &path, &err);
        CHECK(ok && fs::path(path).filename() == "chk-Q4_K_M.gguf", "a cached file with the repo's hash is used as it is");

        touch(idents, "{\"chk-Q4_K_M.gguf\": \"" + h2 + "\"}");
        const fs::path link = r / "snapshots" / "abc123" / "chk-Q4_K_M.gguf";
        unsetenv("LIMBO_HF_UPDATE");   // no terminal here: no question, the outdated copy stays
        ok = limbo::hf::model("fresh/chk-GGUF:Q4_K_M", &path, &err);
        CHECK(ok && fs::exists(path) && fs::exists(r / "blobs" / h1), "a changed file with nobody to ask is kept, not replaced");
        setenv("LIMBO_HF_UPDATE", "no", 1);
        ok = limbo::hf::model("fresh/chk-GGUF:Q4_K_M", &path, &err);
        CHECK(ok && fs::exists(path) && fs::exists(r / "blobs" / h1), "LIMBO_HF_UPDATE=no keeps it too");
        setenv("LIMBO_HF_UPDATE", "yes", 1);   // offline the new copy cannot be had: the outdated one is used, and not removed
        ok = limbo::hf::model("fresh/chk-GGUF:Q4_K_M", &path, &err);
        CHECK(ok && fs::exists(path) && fs::exists(r / "blobs" / h1) && fs::exists(link),
              "LIMBO_HF_UPDATE=yes with the new copy out of reach falls back on the outdated one and does not remove it");
        unsetenv("LIMBO_HF_UPDATE");
        unsetenv("LIMBO_HF_IDENTS");
    }
    return limbo::test::finish("hf");
}
