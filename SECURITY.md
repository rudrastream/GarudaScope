# Security

GarudaScope reads video from files, pipes and other programs, often from sources that nobody has checked. A fault in
reading or analysing such input can be a security problem. Please report it privately, not in a public issue.

## Report a vulnerability

- On GitHub: [report it privately](../../security/advisories/new) under Security.
- Or by e-mail: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>

Please include the version (`garudascope --version`), the command or the API calls, and if possible the input that
causes the problem. You will hear from us within five working days. We tell you when the fix is ready and, if you
like, name you in the release notes.

## Supported versions

| Version | Security fixes |
|---|---|
| 1.0.x | Yes |
| Before 1.0 (GarudaVCA) | No |

## What counts

For example: reading or writing outside a buffer, a crash or a hang caused by input, and anything that lets input run
code. Wrong scores for valid input are bugs; please report them in an [issue](../../issues).
