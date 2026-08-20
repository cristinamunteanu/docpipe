# Agent Rules

## Post-Plan Execution Protocol
When a plan is approved, DO NOT implement the entire plan at once. Start by ONLY creating the basic project scaffolding, and then explicitly ask the user which small slice to tackle first. Wait for confirmation before writing core logic.

## Post-Slice Validation Gate Protocol
After every slice implementation, run the validation gate. Include:
1. Tests run
2. Lint/build result
3. Manual verification steps
4. Any failures found
5. What you fixed
6. Remaining risks

## Temporary File Cleanup
Always delete any temporary test scripts, scratch files, or exploratory code files before finishing a task or committing to version control to keep the repository clean.

## Explanations Over Execution
When asked to explain a plan, slice, or concept, DO NOT write the code yet. Provide the explanation and wait for explicit confirmation before proceeding to code generation.

## Mandatory Public Method Docstrings
All public methods and functions across the codebase MUST have a concise, minimal docstring explaining their purpose. When writing or refactoring code, automatically add docstrings to any public method that lacks one.
