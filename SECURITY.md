# Security Policy

## Supported Versions

Only the latest release is supported. Security fixes are made on the `main` branch and shipped in the next release.

| Version | Supported |
| --- | --- |
| Latest release | Yes |
| Earlier releases | No |

## Reporting a Vulnerability

Do not open a public issue, pull request or discussion for a security vulnerability.

Report it privately through GitHub:

1. Go to the [Security tab](https://github.com/energnn/tensio/security) of the repository.
2. Click **Report a vulnerability**.
3. Fill in the form.

Please include:

- the affected version or commit;
- a description of the vulnerability and its impact;
- the steps to reproduce it, or a proof of concept;
- a fix or a mitigation, if you know one.

The report is visible only to you and to the maintainers of the repository until an advisory is published.

The [EnerGNN project security policy](https://github.com/energnn/.github/blob/main/tsc/SECURITY.md) also applies.

## Loading Problem Instances

`TensioProblem.load` reads the `state.pkl` file of an instance with Python's `pickle`. The training loader does the same with the instances it downloads from a feature store. Loading a pickle file can run any code chosen by whoever wrote it.

Only load problem instances you trust, from a source you control.
