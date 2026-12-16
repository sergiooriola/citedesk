# Changelog

All notable changes to this project are recorded in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Entries can expire: an entry with `expires`, a YYYY-MM-DD day, is no longer said once that
  day ends in the deployment's new `time_zone`, which a deployment with such an entry has to
  state. The service takes up each day's entries with its first reply after midnight there,
  and an exam goes by the entries of the day it starts on. An office entry cannot expire,
  since every hand-off cites one.

### Changed

- An unsupported claim fails the exam only when it comes back in at least two runs of the
  same case, or in the only run of a case put once; forbidden text still fails it in a
  single run. Failing on any one unsupported claim failed most exams of a sound assistant,
  on rewordings of its entries that did not repeat. The report and the summary
  list the cases that failed the exam (`blocking`) and the one-off claims to read
  (`one_off`).

### Fixed

- `citedesk serve` no longer writes uvicorn's access log. Behind a proxy it recorded the
  address of everyone who wrote to the service, from `X-Forwarded-For`, in the system log;
  the service's own line for each reply stays.
- A reply that the output limit cuts short in the middle of its JSON is rejected as
  truncated, with its cost counted, instead of failing the request: the service answered
  with an error rather than the fallback, and `citedesk exam` stopped with a
  `ValidationError`.

## [0.1.0] - 2026-10-12

### Added

- Records: with a `records` section, the service posts each exchange, with its cost and how
  long it took, to an address of the organisation's own once the reply has been sent. The
  request takes a `conversation` name so that the exchanges of one can be read together.
- Restricted access: with an `access` section, a deployment replies only to people signed
  in with an identity provider and named on a list. The service checks the signature of
  their token against the provider's published keys.
- The service: `citedesk serve` puts a deployment behind an HTTP interface with a key, a
  rate limit for each client and for all of them, bounds on messages and conversations, and
  a daily budget in dollars after which every reply is the fallback. The limits and the
  model's prices are part of the deployment file.
- Judge calibration: `citedesk calibrate` has the judge read replies with known faults and
  reports every invented fact it missed and every false alarm it raised. The example
  deployment has 27 samples.
- The exam: `citedesk exam` puts every case of a cases file to the assistant several times,
  grades each reply by rule and with a second model that checks it claim by claim against
  the entries, and passes only with no forbidden or invented content and a pass rate over
  the pass mark.
- Deployment files: one JSON file holds where the entries are, the office entries, the
  fallback message, the organisation's rules, and the model and effort. `citedesk ask` puts
  one question to a deployment.

- The core assistant: it answers from a file of reviewed entries, the model returns the
  entries behind each reply, and a reply whose citations do not hold is replaced by a fixed
  fallback message. Claude is the first supported model, through Anthropic's API.
- Project scaffolding: packaging with uv, linting and formatting with Ruff, strict type
  checking with mypy, tests with pytest and continuous integration on GitHub Actions.

### Changed

- The project is marked alpha instead of pre-alpha, in the README and in the package's
  classifiers: it runs a public assistant in production. Its interfaces may still change
  before 1.0.
- A message that asks nothing, such as a greeting, gets a short reply that rests on the
  entry about the assistant itself, and the office's contact details are given on a hand-off
  or when asked for, not as a closing line. With no such entry a greeting could only rest on
  the office entries, so "hello" was answered with a telephone number.
- The service takes its secret in `X-Citedesk-Key` and the visitor's identity in
  `X-Citedesk-Client`, both set by the web server in front of it, instead of a bearer token
  and a `client` field in the body: a browser that chooses its own client value has no rate
  limit.
- The judge accepts a claim that applies an entry to the person's own case when the case
  falls within what the entry says, and still rejects one that stretches the entry.
- The model now states the language of the person's message before it writes, and
  `Reply.language` carries it. With the entries in one language, a small model otherwise
  tends to reply in that language whatever the person wrote in.
- The instructions are stricter about what the exam showed going wrong: a hand-off does
  not explain who decides or why, conditions keep the entries' own words, nothing is
  denied because the entries are silent about it, and every entry behind a passing remark
  is cited.

[Unreleased]: https://github.com/sergiooriola/citedesk/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/sergiooriola/citedesk/releases/tag/v0.1.0
