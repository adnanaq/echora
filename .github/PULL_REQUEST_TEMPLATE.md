## Type of Change

- [ ] `feat`: New feature (minor version bump)
- [ ] `fix`: Bug fix (patch version bump)
- [ ] `docs`: Documentation only changes
- [ ] `style`: Code style changes (formatting, no logic change)
- [ ] `refactor`: Code refactoring (no functional changes)
- [ ] `test`: Adding or updating tests
- [ ] `chore`: Build process, dependency updates, etc.
- [ ] `BREAKING CHANGE`: Breaking API changes (major version bump)

## Summary

<!-- Brief description of what this PR does -->

## Reviewers

<!-- Optional: @team or @person -->

## Changes

<!-- Detailed list of changes made -->

-
-
-

## Testing

<!-- How was this tested? -->

## Related Issues (Optional)

<!-- Link to related issues if they exist, e.g., "Closes #123", "Fixes #45" -->
<!-- If no issue exists, explain the motivation/context in the Summary section above -->

N/A

## Breaking Changes (If Any)

<!-- Describe breaking changes and any migration steps required -->

## Questions for Reviewers (Optional)

<!-- What should reviewers pay extra attention to? -->

## Checklist

<!-- Tick the groups that apply to what this PR changes. -->

- [ ] Code follows conventional commit format
- [ ] Documentation updated (if needed)

Python:

- [ ] Type checks pass (`uv run ty check scripts/ libs/ apps/`)
- [ ] Code formatted with ruff (`uv run ruff format --check .`)
- [ ] Linting passes (`uv run ruff check .`)
- [ ] Tests pass (`./pants test ::`)

Rust:

- [ ] Code formatted (`cargo fmt --all -- --check`)
- [ ] Clippy passes (`SQLX_OFFLINE=true cargo clippy --workspace --all-targets -- -D warnings`)
- [ ] Tests pass with coverage of at least 99% (`cargo llvm-cov --workspace`, then `cargo llvm-cov report --fail-under-lines 99`, with `DATABASE_URL` and `NATS_TEST_URL` set)
- [ ] Doc tests pass (`SQLX_OFFLINE=true cargo test --workspace --doc`)
- [ ] Query data updated after any SQL change (`cargo sqlx prepare --workspace -- --all-targets`)

Observability:

- [ ] Alert rules checked and tested after any rule change (see `docs/observability.md`, Smoke Checks)
