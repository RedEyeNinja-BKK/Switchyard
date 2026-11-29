import sys

from turnstone.core.providers import _retry_scope as r

# A scheme'd URL with no port is exactly one origin (443), not two.
n = r.configure("https://switchyard-vm.tailc8ef7b.ts.net")
assert n == 1, n
assert r.suppresses("https://switchyard-vm.tailc8ef7b.ts.net/v1") is True
assert r.suppresses("https://switchyard-vm.tailc8ef7b.ts.net:4000/v1") is False, "bare host must not widen to a non-default port"
assert r.suppresses("https://api.openai.com/v1") is False
assert r.suppresses("") is False
assert r.suppresses("not a url") is False


class S:
    def get(self, k):
        assert k == "model.sdk_retry_suppressed_origins", k
        return "https://switchyard-vm.tailc8ef7b.ts.net, http://router.internal:4000"


assert r.configure_from_settings(S()) == 2, r.described()
assert r.suppresses("http://router.internal:4000/v1") is True
assert r.suppresses("https://switchyard-vm.tailc8ef7b.ts.net/v1") is True


class B:
    def get(self, k):
        raise RuntimeError("store down")


assert r.configure_from_settings(B()) == 2, "a raising store must keep the declaration in force"

# A bare host expands to exactly its two default-port origins, and no more.
assert r.configure("router.internal") == 2, r.described()
assert r.suppresses("https://router.internal/v1") is True
assert r.suppresses("http://router.internal/v1") is True
assert r.suppresses("http://router.internal:8080/v1") is False
assert r.configure_from_settings(None) == 0
r.reset()
assert r.suppresses("https://switchyard-vm.tailc8ef7b.ts.net") is False
print("forward-ok 6/6")
