"""소스 연결. 소스마다 같은 형식(검색 쪽 넘김, 상세 조회, 참고문헌·인용 조회)을 둔다."""
from .kci import KciClient, load_key
from .openalex import OpenAlexClient, restore_abstract
from .redact import redact, redact_message
from .transport import Caller, Verdict

__all__ = ["KciClient", "OpenAlexClient", "load_key", "restore_abstract", "redact", "redact_message", "Caller",
           "Verdict"]
