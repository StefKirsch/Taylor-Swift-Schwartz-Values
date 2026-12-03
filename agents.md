# AGENTS.md

## Declare and document AI use and AI Act status

- Document AI *usage* for the development of this project with the help of the `aidecl.yaml` standard as is recommended by their documentation.
- Make sure that the purpose, summary or activity respectively don't become a description of the project. Let the codebase to speak for itself and don't mention functionality or features.
- Populate the section on EU AI Act legal status of the codebase itself according to their documentation and your own assessment.
- Leave placeholders for bits to be filed in by a human reviewer, e.g. `declared_by` unless they are already filled in. Do not discuss the status or need for review itself.
- Assume that the codebase will be made public via an Open Source License.

## Modifications

- Perform all modifications and additions to the code base so that they qualify as atomic commits. Only implement changes that are necessary for the requested modifications or additions. If you spot issues or inconsistencies while working on other tasks, complete the assigned task and only afterwards point out the issues out to the user and ask if they want you to fix them.
- Aim for as much consistency as possible within the code base as possible. Before implementing a change, check across the code base how similar functionality as the one you are working on are handled and describes. This also applies to comments and textual output.
