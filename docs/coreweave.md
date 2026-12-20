# CoreWeave

Use the `marin` Iris hub at `https://iris.oa.dev` to run Marin workloads on
CoreWeave. Run the VM commands below from `~/repos/marin-br/main`. The cluster and
storage paths in this guide were checked on 2026-12-18. Use live Iris output and
Marin's current configs when planning a new run.

## Access and placement

Run `cloudflared` on the worker as the account that will use Iris. Open the
printed URL on your desktop, sign in with your OpenAthena account, and leave the
command running until it exits. The session is cached on the worker and can be
reused from subsequent SSH sessions. The verified worker session had a 24-hour
lifetime. Sign in again when Iris reports that it has expired.

For unattended access, use an authorized Cloudflare Access service-token pair in
`CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET`.
Direct access to a CoreWeave spoke uses its Kubernetes context and port-forward
from the operator guide. [Iris authentication](https://github.com/marin-community/marin/blob/main/lib/iris/OPS.md#authentication-interactive--headless) · [Direct CoreWeave access](https://github.com/marin-community/marin/blob/main/lib/iris/docs/coreweave.md#connecting)

```bash
cloudflared access login --quiet https://iris.oa.dev
uv run --locked --package marin-iris --no-default-groups iris --cluster=marin rpc controller list-peers
```

| Iris peer | Typical hardware | Starting point |
| --- | --- | --- |
| `cw-us-east-02a` | H100 and CPU | H100 training and evaluation |
| `cw-rno2a` | H100 and CPU | Another H100 option and a peer used for data processing |
| `cw-us-east-08a` | GB200 and CPU | Blackwell workloads |

Check reachability, advertised hardware, and availability in `list-peers` before
choosing. The hub has no local workers. `cw-us-west-04a` is a CI cluster in the
checked-in config, outside the research peer list. [Current hub peers](https://github.com/marin-community/marin/blob/main/lib/iris/config/marin.yaml) · [Reading live federation status](https://github.com/marin-community/marin/blob/main/lib/iris/docs/federation.md#observing-federation)

Pass `--target-cluster` on the root job when it needs a specific peer. Iris places
the entire job tree on that peer, including any GPU gang the driver launches.
Use `iris --cluster=marin job describe <job-id>` for job state and `task describe
<task-id>` to confirm where a task ran. [Cloud GPU tutorial](https://github.com/marin-community/marin/blob/main/docs/tutorials/cloud-gpu.md) · [Federation reference](https://github.com/marin-community/marin/blob/main/lib/iris/docs/federation.md#only-whole-root-jobs-are-federated)

For batch work, set `--priority batch` on the driver and let children inherit it.
Prefer whole-node GPU requests for gangs and use the current recipe for topology
and replica counts. Size the CPU driver and any Zephyr coordinator for dependency
setup and peak memory. Kubernetes enforces the task's memory limit. [Priority bands](https://github.com/marin-community/marin/blob/main/lib/iris/docs/priority-bands.md) · [CoreWeave scheduling and resources](https://github.com/marin-community/marin/blob/main/lib/iris/docs/coreweave.md#architecture)

## Storage paths

Check `MARIN_PREFIX` inside the job before resolving relative storage paths. Iris
sets it from the peer config, and peers can use different roots. Use explicit
`s3://` URLs when you mean a particular dataset or checkpoint, especially when
moving a run between peers. Get approval before reading or copying GCS data from
CoreWeave because transfers can incur egress charges. [Marin storage guidance](https://github.com/marin-community/marin/blob/main/docs/tutorials/cloud-gpu.md#keep-data-on-coreweave)

| Path | What to look for |
| --- | --- |
| `s3://marin-us-east-02a/marin` | Shared research data and outputs. Default job root on `cw-us-east-02a` and `cw-us-east-08a` at review time. |
| `s3://marin-us-east-02a/MarinFold/` | MarinFold data at a bucket-root prefix, alongside other project prefixes. |
| `s3://marin-us-east-08a/marin` | Default job root on `cw-rno2a` at review time. |
| `s3://marin-us-east-08a/tmp/ttl=1d/` | One-day tier in Marin's shared CoreWeave scratch bucket. Use `marin_temp_bucket()` to resolve the active scratch path for disposable output. |
| `s3://hero-checkpoints` | Reserved for hero checkpoints. Use the URI in the training recipe. |

The bucket map and scratch default live in the [CoreWeave data config](https://github.com/marin-community/marin/blob/main/config/coreweave.yaml). Check each [Iris peer config](https://github.com/marin-community/marin/tree/main/lib/iris/config) for its `MARIN_PREFIX`. `fsutil ls` lists configured buckets with no URL and checks live access when given a bucket or prefix. [fsutil reference](https://github.com/marin-community/marin/blob/main/docs/references/fsutil.md)

## Browsing CoreWeave storage

### From the VM with `fsutil`

After Iris sign-in, mint one temporary profile. It works for humans and agents
and is reused across direct storage reads until the printed expiration or shell
exit. The `marin` broker issued a 12-hour credential by default at review time.
`--duration 3600` requests one hour. The shell uses the public CoreWeave endpoint
and removes its private credentials file at exit. A separate SSH session used
the cached login to mint a one-hour credential and list metadata under
`s3://marin-us-east-02a/marin/` without submitting an Iris job. [Tested Marin credential flow](https://github.com/marin-community/marin/blob/6ea17c2e248e202f72ffef8d30025f6fd1598ba4/docs/ops/coreweave-user-migration.md#L42-L72) · [Current broker limit](https://github.com/marin-community/marin/blob/main/lib/iris/config/marin.yaml)

```bash
(
  set -euo pipefail
  cd ~/repos/marin-br/main
  unset CW_KEY_ID CW_KEY_SECRET CW_SESSION_TOKEN
  unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_CONFIG_FILE
  AWS_SHARED_CREDENTIALS_FILE=$(mktemp "${TMPDIR:-/tmp}/marin-cw.XXXXXXXX")
  export AWS_SHARED_CREDENTIALS_FILE AWS_PROFILE=coreweave
  trap 'unlink "$AWS_SHARED_CREDENTIALS_FILE"' EXIT

  uv run --locked --package marin-iris --no-default-groups iris --cluster=marin auth cw-s3-creds |
    jq -er '
      ("CoreWeave credentials expire at \(.Expiration)\n" | stderr | empty),
      "[coreweave]",
      "aws_access_key_id=\(.AccessKeyId)",
      "aws_secret_access_key=\(.SecretAccessKey)",
      (select(.SessionToken) | "aws_session_token=\(.SessionToken)")
    ' > "$AWS_SHARED_CREDENTIALS_FILE"

  bash --noprofile --norc
)
```

Run the desired commands inside the shell, for example
`uv run --locked --package marin-rigging --no-default-groups fsutil ls s3://marin-us-east-02a/MarinFold/`.
For noninteractive use, replace the final `bash` line with the commands to run.
When helping a user with an ad-hoc read, include the command and how to read the
printed expiration. Start a new shell with the same setup when the profile expires.

### From a CoreWeave Iris job

Iris supplies non-sandbox jobs with a storage profile and the in-cluster LOTA
endpoint. Eligible running tasks renew their CoreWeave credentials through that
profile even after the submitter's session expires. New submissions still need a
valid Iris session. Sandbox jobs need separate storage configuration. LOTA caches
are cluster-local, so plan for cold reads when moving compute. [In-job storage credentials](https://github.com/marin-community/marin/blob/6ea17c2e248e202f72ffef8d30025f6fd1598ba4/docs/ops/coreweave-user-migration.md#L23-L40) · [Task renewal requirements](https://github.com/marin-community/marin/blob/deb02da31f1625165bf160892848fe69402c4fdb/lib/iris/docs/secrets.md#coreweave-storage-keys) · [CoreWeave storage access](https://github.com/marin-community/marin/blob/main/lib/iris/docs/coreweave.md#coreweave-ai-object-storage-access)

For CLI use, include `marin-rigging` in the job environment. Use `fsutil ls` to
inspect a prefix, `fsutil cat --raw` to read a file, or `fsutil cp --no-clobber`
to copy one. From the checkout, a read-only job can be submitted as follows.

```bash
uv run --locked --package marin-iris --no-default-groups iris --cluster=marin job run \
  --target-cluster cw-us-east-02a --sync-package marin-rigging \
  --tracking-category development --description 'List a CoreWeave storage prefix' \
  -- fsutil ls s3://marin-us-east-02a/MarinFold/
```

Rigging's `StoragePath` is one tested Python option for file-style reads and
writes. This example writes to a fresh lifecycle-managed prefix in the job.
[Marin's in-job example](https://github.com/marin-community/marin/blob/6ea17c2e248e202f72ffef8d30025f6fd1598ba4/docs/ops/coreweave-user-migration.md#L32-L40) · [StoragePath API](https://github.com/marin-community/marin/blob/6ea17c2e248e202f72ffef8d30025f6fd1598ba4/lib/rigging/src/rigging/filesystem/storage_path.py#L285-L339)

```python
from uuid import uuid4

from rigging.filesystem.cluster_config import marin_temp_bucket
from rigging.filesystem.storage_path import StoragePath

scratch = StoragePath(marin_temp_bucket(ttl_days=1, prefix=f"storage-example/{uuid4().hex}"))
obj = scratch / "example.txt"
obj.write_text("CoreWeave storage example\n")
print(obj.read_text())
obj.rm()
```

Use `exists()` before listing a fresh scratch prefix with `StoragePath`.
For cleanup, prefer deleting exact objects you created. Before running
`fsutil rm --recursive` or `StoragePath.rmtree()`, verify every object in the
unique test prefix. VM `fsutil` and both in-job paths passed write, read-back,
single-object deletion, and recursive deletion checks on 2026-12-18.
