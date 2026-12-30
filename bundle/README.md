# Quest · MetaX C550

[简体中文](README.zh-CN.md) · [English](README.md) · [Evaluation](EVALUATION.md) · [MXPilot](https://www.gitlink.org.cn/MXPilot/mxpilot)

**Paged KV caching and multi-step decoding under a fixed budget**

Local paired replay · 2026-12-22  
The 1 required candidate runs recorded 150,144 element comparisons against CPU references with zero tolerance violations.Counts include repeated comparisons. Formal E2/E3 qualification and performance evaluation remain open.

> One sequence. Production scheduling is outside scope.

## Verify the saved results first

Install Git and Python 3.10+. After cloning, this step needs no network, model or GPU.


```bash
git clone https://www.gitlink.org.cn/MXPilot/maca-quest-3eeaee90.git
cd maca-quest-3eeaee90
python3 -IB evaluate.py --verify
```


`VERIFIED` means the manifests and recorded checks agree. Inspect the [results](results.json) and [case table](EVALUATION.md).

## Prepare the patched source

[MIT](LICENSE) · [01c1623bf9395009520874e989e29f683203b357](https://github.com/mit-han-lab/Quest/tree/01c1623bf9395009520874e989e29f683203b357) · [Patch](candidate.diff)


```bash
curl --fail --location --proto "=https" --proto-redir "=https" https://codeload.github.com/mit-han-lab/Quest/tar.gz/01c1623bf9395009520874e989e29f683203b357 -o upstream.tar.gz
python3 -IB evaluate.py --check-patch --archive upstream.tar.gz
python3 -IB evaluate.py --export patched-src --archive upstream.tar.gz
```


Export writes to a new directory. The test runner uses separate temporary trees. It leaves your working checkout untouched.

## Replay on C550

The recorded setup used one MetaX C550 slice, MACA 3.10.2.6, PyTorch 2.10.0+metax3.10.2.6 and Python 3.12. Use a Linux account without root privileges on a MetaX PyTorch installation. Keep vendor packages available in a fresh virtual environment.


```bash
python3.12 -m venv --system-site-packages .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: --no-deps --require-hashes -r requirements.txt
python3 -IB evaluate.py --run --archive upstream.tar.gz
```


Each successful case prints `REPLAY_OK`. The requirements list contains only extra wheels. Check [environment.json](environment.json) for the base environment.

## Upstream files changed by this patch

- [quest/utils/decode_wrapper.py](https://github.com/mit-han-lab/Quest/blob/01c1623bf9395009520874e989e29f683203b357/quest/utils/decode_wrapper.py)
- [quest/utils/__init__.py](https://github.com/mit-han-lab/Quest/blob/01c1623bf9395009520874e989e29f683203b357/quest/utils/__init__.py)
