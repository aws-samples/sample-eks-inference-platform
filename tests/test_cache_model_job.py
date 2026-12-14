"""The copy job of `platformctl cache-model`: a Hugging Face repo into the
streaming layout of the S3 model cache.

It runs in the cluster (a 626 GB copy needs no laptop and no disk): every file
is streamed from Hugging Face into an S3 multipart upload and checked against
the hash Hugging Face publishes for it. A file already in S3 with the right
size is kept, so a retry resumes. The marker that says "complete" is removed
before anything changes and written only after every file is verified; a
model is streamed only when the marker exists.

The Hugging Face API, its downloads and S3 are faked.
"""
from __future__ import annotations

import hashlib
import io
import json

import pytest

import cache_model_job as job

SHA = "c0ffee" * 6 + "abcd"


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class Repo:
    """A fake Hugging Face repo: files, the API answer, and downloads."""

    def __init__(self, files: dict[str, bytes], lfs: set[str] = frozenset(), corrupt: set[str] = frozenset()):
        self.files, self.lfs, self.corrupt = files, set(lfs), set(corrupt)
        self.requests: list[tuple[str, str | None]] = []

    def info(self) -> dict:
        siblings = []
        for path, data in self.files.items():
            entry = {"rfilename": path, "size": len(data), "blobId": git_blob_sha1(data)}
            if path in self.lfs:
                entry["lfs"] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            siblings.append(entry)
        return {"sha": SHA, "siblings": siblings}

    def open(self, url: str, token: str | None):
        self.requests.append((url, token))
        if "/api/models/" in url:
            return io.BytesIO(json.dumps(self.info()).encode())
        path = url.split(f"/resolve/{SHA}/", 1)[1]
        data = self.files[path]
        return io.BytesIO(data[:-1] + b"X" if path in self.corrupt else data)


class S3:
    """objects: key -> bytes; meta: key -> the object's user metadata."""

    def __init__(self, objects: dict[str, bytes] | None = None, meta: dict[str, dict] | None = None):
        self.objects = dict(objects or {})
        self.meta = {k: dict((meta or {}).get(k, {})) for k in self.objects}
        self.log: list[tuple[str, str]] = []

    def head(self, key: str) -> dict | None:
        if key not in self.objects:
            return None
        return {"size": len(self.objects[key]), "metadata": dict(self.meta.get(key, {}))}

    def upload(self, reader, key: str, metadata: dict) -> None:
        self.objects[key] = reader.read()
        self.meta[key] = dict(metadata)
        self.log.append(("put", key))

    def put_json(self, key: str, doc: dict) -> None:
        self.objects[key] = json.dumps(doc).encode()
        self.meta[key] = {}
        self.log.append(("put", key))

    def delete(self, key: str) -> None:
        self.objects.pop(key, None)
        self.meta.pop(key, None)
        self.log.append(("delete", key))


FILES = {
    "config.json": b'{"model_type": "x"}',
    "tokenizer.json": b'{"tok": 1}',
    "model-00001-of-00002.safetensors": b"A" * 1000,
    "model-00002-of-00002.safetensors": b"B" * 1000,
    "model.safetensors.index.json": b'{"weight_map": {}}',
    "pytorch_model.bin": b"old weights",
    "original/consolidated.00.pth": b"original",
    ".gitattributes": b"*.safetensors filter=lfs",
    "README.md": b"# card",
}
LFS = {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "pytorch_model.bin"}


def run(repo: Repo, s3: S3, model: str = "org/m", revision: str = "main", token: str | None = None) -> dict:
    return job.cache_model(model, revision, token, open_url=repo.open, s3=s3, concurrency=2)


class TestWhatIsCopied:
    def test_safetensors_and_everything_vllm_reads_but_not_other_weight_formats(self):
        assert job.select_files(Repo(FILES, LFS).info()["siblings"]) == sorted([
            "config.json", "tokenizer.json", "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors", "model.safetensors.index.json", "README.md"])

    def test_a_repo_without_safetensors_is_refused(self):
        with pytest.raises(job.CacheError, match="safetensors"):
            job.select_files(Repo({"config.json": b"{}", "pytorch_model.bin": b"w"}).info()["siblings"])

    def test_a_path_that_leaves_the_model_directory_is_refused(self):
        with pytest.raises(job.CacheError, match="path"):
            job.select_files([{"rfilename": "../x.safetensors", "size": 1}])


class TestCopy:
    def test_every_selected_file_lands_under_the_models_prefix(self):
        s3 = S3()
        result = run(Repo(FILES, LFS), s3)
        for path in job.select_files(Repo(FILES, LFS).info()["siblings"]):
            assert s3.objects[f"weights/org/m/{path}"] == FILES[path]
        assert result["revision"] == SHA and result["copied"] == 6 and result["kept"] == 0

    def test_downloads_are_pinned_to_the_resolved_revision(self):
        repo = Repo(FILES, LFS)
        run(repo, S3())
        downloads = [u for u, _ in repo.requests if "/resolve/" in u]
        assert downloads and all(f"/resolve/{SHA}/" in u for u in downloads)

    def test_the_marker_is_written_last_and_says_what_was_copied(self):
        s3 = S3()
        run(Repo(FILES, LFS), s3)
        assert s3.log[-1] == ("put", "weights/.complete/org/m.json")
        marker = json.loads(s3.objects["weights/.complete/org/m.json"])
        assert marker["model"] == "org/m" and marker["revision"] == SHA
        assert marker["bytes"] == sum(len(FILES[p]) for p in marker["files"]) and len(marker["files"]) == 6

    def test_a_file_already_there_with_its_size_and_published_hash_is_kept(self):
        data = FILES["model-00001-of-00002.safetensors"]
        key = "weights/org/m/model-00001-of-00002.safetensors"
        s3 = S3({key: data}, {key: {job.HASH_METADATA: "sha256:" + hashlib.sha256(data).hexdigest()}})
        result = run(Repo(FILES, LFS), s3)
        assert ("put", key) not in s3.log
        assert result["kept"] == 1 and result["copied"] == 5

    def test_a_file_there_with_another_size_is_copied_again(self):
        key = "weights/org/m/config.json"
        s3 = S3({key: b"short"}, {key: {job.HASH_METADATA: "gitsha1:" + git_blob_sha1(b"short")}})
        run(Repo(FILES, LFS), s3)
        assert s3.objects[key] == FILES["config.json"]

    def test_a_file_there_with_the_same_size_but_other_content_is_copied_again(self):
        key = "weights/org/m/config.json"
        same_size = b"x" * len(FILES["config.json"])
        s3 = S3({key: same_size}, {key: {job.HASH_METADATA: "gitsha1:" + git_blob_sha1(same_size)}})
        run(Repo(FILES, LFS), s3)
        assert s3.objects[key] == FILES["config.json"]

    def test_a_file_there_without_a_recorded_hash_is_copied_again(self):
        key = "weights/org/m/config.json"
        s3 = S3({key: FILES["config.json"]})
        run(Repo(FILES, LFS), s3)
        assert ("put", key) in s3.log

    def test_an_old_marker_is_removed_before_anything_changes(self):
        s3 = S3({"weights/.complete/org/m.json": b"{}"})
        run(Repo(FILES, LFS), s3)
        first_change = next(entry for entry in s3.log)
        assert first_change == ("delete", "weights/.complete/org/m.json")

    def test_a_complete_copy_of_the_same_revision_changes_nothing(self):
        s3 = S3()
        run(Repo(FILES, LFS), s3)
        s3.log.clear()
        result = run(Repo(FILES, LFS), s3)
        assert s3.log == [] and result["copied"] == 0

    def test_the_token_goes_to_hugging_face_only(self):
        repo = Repo(FILES, LFS)
        run(repo, S3(), token="hf_secret")
        assert all(tok == "hf_secret" for url, tok in repo.requests if url.startswith("https://huggingface.co/"))
        assert all(tok is None for url, tok in repo.requests if not url.startswith("https://huggingface.co/"))


class TestVerification:
    @pytest.mark.parametrize("bad", ["model-00002-of-00002.safetensors", "config.json"])
    def test_a_file_that_does_not_match_its_published_hash_fails_the_run(self, bad):
        s3 = S3()
        with pytest.raises(job.CacheError, match=bad):
            run(Repo(FILES, LFS, corrupt={bad}), s3)
        assert f"weights/org/m/{bad}" not in s3.objects, "the bad copy is removed"
        assert "weights/.complete/org/m.json" not in s3.objects

    def test_the_model_id_is_validated(self):
        with pytest.raises(job.CacheError, match="model id"):
            run(Repo(FILES, LFS), S3(), model="../etc")


class TestRefusalsAreFinal:
    """A repo the cache cannot serve is refused once, with what to do instead:
    the Job fails without retrying (exit code 3, its podFailurePolicy), and
    `platformctl cache-model` says so before it starts a Job at all. Found live
    (Stockholm, 2026-12-05): a -GGUF repo was retried four times."""

    def test_gguf_only_names_the_format_and_the_repo_to_cache_instead(self):
        siblings = Repo({"config.json": b"{}", "Qwen4-35B-A3B-Q4_K_M.gguf": b"w"}).info()["siblings"]
        with pytest.raises(job.RepoNotServable) as e:
            job.select_files(siblings, card={"base_model": "Qwen/Qwen4-35B-A3B"})
        msg = str(e.value)
        assert "GGUF" in msg and "safetensors" in msg
        assert "./platformctl cache-model Qwen/Qwen4-35B-A3B" in msg

    def test_base_model_as_a_list(self):
        siblings = Repo({"m.gguf": b"w"}).info()["siblings"]
        with pytest.raises(job.RepoNotServable, match="cache-model org/base"):
            job.select_files(siblings, card={"base_model": ["org/base"]})

    def test_without_a_base_model_it_says_what_to_look_for(self):
        siblings = Repo({"pytorch_model.bin": b"w"}).info()["siblings"]
        with pytest.raises(job.RepoNotServable, match="publishes .safetensors"):
            job.select_files(siblings)

    def test_an_unsafe_path_is_final_too(self):
        with pytest.raises(job.RepoNotServable):
            job.select_files([{"rfilename": "../x.safetensors", "size": 1}])

    def test_a_refusal_is_still_a_cache_error(self):
        assert issubclass(job.RepoNotServable, job.CacheError)

    def test_the_job_exits_3_on_a_refusal_and_1_on_a_failure(self, monkeypatch):
        monkeypatch.setenv("MODEL_ID", "org/m")
        monkeypatch.setenv("BUCKET", "b")
        monkeypatch.setattr(job, "BotoS3", lambda bucket: object())
        monkeypatch.setattr(job, "cache_model", lambda *a, **k: (_ for _ in ()).throw(job.RepoNotServable("no")))
        assert job.main() == job.EXIT_REFUSED == 3
        monkeypatch.setattr(job, "cache_model", lambda *a, **k: (_ for _ in ()).throw(job.CacheError("hash")))
        assert job.main() == 1

    def test_the_card_comes_from_the_api_answer(self):
        repo = Repo({"m.gguf": b"w"})
        info = repo.info()
        info["cardData"] = {"base_model": "org/base"}
        repo.info = lambda: info
        with pytest.raises(job.RepoNotServable, match="cache-model org/base"):
            job.cache_model("org/m-GGUF", "main", None, open_url=repo.open, s3=S3())
