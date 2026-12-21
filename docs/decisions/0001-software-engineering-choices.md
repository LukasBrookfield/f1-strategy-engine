## ADR 001: Software engineering choices
### Context
- As this is a large project with many dependencies, it needs an efficient and easy-to-use package manager.
- It would also be nice to have a simplified pipeline for running and testing the project
### Decision
- I chose to use ```uv``` instead of the standard ```pip``` for my package manager, as it is the modern standard for scalable Python projects. It offers many advantages, such as faster installation and easy package syncing.
- I then made a ```Makefile``` to document the crucial ```uv``` commands needed to setup, format and run my project.
- I also have a ```ci.yml``` inside ```.github/workflows``` so that a simple ruff and pytest pipeline runs for every pull request and push.
### Consequences
- All the project settings are in ```pyproject.toml```
- ```make setup``` syncs all dependencies into ```.venv```
- ```make test``` runs the full testing pipeline
- ```make lint``` runs the ruff linter and formatting checks
- ```make format``` fixes lint errors and formats the code
- CI runs offline: the tests use one committed race (2024 round 15, 128 KB, in ```tests/fixtures```), and anything that needs the internet carries a ```network``` marker and is skipped by default
- Merging into ```main``` needs a pull request and a passing CI run. I checked this with a deliberately failing test: GitHub refused the merge
- **Negative:** ```uv``` is slightly less well known and used than ```pip```, which was my other consideration
