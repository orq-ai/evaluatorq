"""Property tests for `scrub_known_secrets`: a planted credential never survives scrubbing, whatever surrounds it."""

from __future__ import annotations

from hypothesis import assume, given
from hypothesis import strategies as st

from evaluatorq.common.redact import scrub_known_secrets

_UPPER = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
_ALNUM = _UPPER + _UPPER.lower() + '0123456789'
_B64URL = _ALNUM + '-_'


def _run(alphabet, size):
    return st.text(alphabet=alphabet, min_size=size, max_size=size)


# Each strategy yields (text to plant, the secret part that must not survive). Formats follow the provider docs
# the scrubber was built from; a labelled value is planted with its label, since the label is what marks it.
_secrets = st.one_of(
    _run(_UPPER + '0123456789', 16).map(lambda body: (f'AKIA{body}',) * 2),
    _run(_ALNUM, 36).map(lambda body: (f'ghp_{body}',) * 2),
    _run(_B64URL, 40).map(lambda body: (f'sk-proj-{body}',) * 2),
    _run(_ALNUM, 24).map(lambda body: (f'sk_live_{body}',) * 2),
    st.tuples(_run(_B64URL, 20), _run(_B64URL, 24), _run(_B64URL, 32)).map(
        lambda parts: (f'eyJ{parts[0]}.eyJ{parts[1]}.{parts[2]}',) * 2
    ),
    _run(_ALNUM, 24).map(lambda body: (f'https://hooks.slack.com/services/T0001/B0002/{body}',) * 2),
    _run(_ALNUM + '+/', 64).map(
        lambda body: (f'-----BEGIN RSA PRIVATE KEY-----\n{body}\n-----END RSA PRIVATE KEY-----', body)
    ),
    st.tuples(st.sampled_from(['PGPASSWORD=', '--password=', '--token ', 'mysql -u root -p']), _run(_ALNUM + '!@#%^*', 12))
    .map(lambda pair: (pair[0] + pair[1], pair[1])),
)
_prose = st.text(st.characters(codec='utf-8', exclude_categories=('Cs',)), max_size=30)
_separators = st.sampled_from([' ', '\n', '\t', ' "', '" ', " '", "' ", ' (', ') ', ': ', ' = '])


@given(secret=_secrets, before=_prose, after=_prose, left=_separators, right=_separators)
def test_a_planted_secret_never_survives_scrubbing(secret, before, after, left, right):
    planted, value = secret
    assume(value not in before and value not in after)

    scrubbed = scrub_known_secrets(f'{before}{left}{planted}{right}{after}')

    assert value not in scrubbed


@given(text=st.text())
def test_scrubbing_is_idempotent(text):
    once = scrub_known_secrets(text)

    assert scrub_known_secrets(once) == once
