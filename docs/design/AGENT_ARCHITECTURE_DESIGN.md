# HAINDY Agent Architecture Design Document

## Overview
This document defines the conceptual architecture and responsibilities of the multi-agent system in HAINDY. It clarifies the roles, boundaries, and interactions between agents to ensure a cohesive and efficient testing framework.

## Core Philosophy
HAINDY employs a specialized multi-agent architecture where each agent has a focused domain of expertise. Agents collaborate through well-defined interfaces while maintaining independent decision-making capabilities within their domains.

## Agent Roles and Responsibilities

### 1. Test Planner Agent

#### Purpose
The Test Planner Agent is responsible for understanding high-level requirements and transforming them into structured, executable test plans.

#### Core Responsibilities
- **Requirement Analysis**: Parse and understand various input formats (PRDs, user stories, URLs, natural language descriptions)
- **Test Plan Generation**: Create hierarchical test plans with clear structure
- **Coverage Determination**: Ensure comprehensive test coverage based on requirements
- **Step Intent Tagging**: Label each test step as setup, validation, or group assertion so the runner can apply the right execution heuristics
- **Priority Assignment**: Determine test case priorities based on criticality

#### Data Model Hierarchy
```
Test Plan
    ├── Metadata (name, description, source, creation date)
    ├── Test Case 1
    │   ├── ID & Name
    │   ├── Description
    │   ├── Priority (Critical/High/Medium/Low)
    │   ├── Prerequisites
    │   ├── Test Steps
    │   │   ├── Step 1 (action, expected result, intent)
    │   │   ├── Step 2 (action, expected result, intent)
    │   │   └── Step N (action, expected result, intent)
    │   └── Post-conditions
    └── Test Case N
```

#### Outputs
1. **JSON Format**: Machine-readable test plan for execution
2. **Markdown Format**: Human-readable documentation for review and understanding

#### Key Design Principles
- **Completeness**: Every requirement should map to at least one test case
- **Clarity**: Each step should be unambiguous and actionable
- **Intent-Driven Output**: Every step encodes its execution intent so downstream agents can tailor effort (setup vs. validation vs. grouped assertions)
- **Independence**: Test cases should be executable independently when possible
- **Traceability**: Clear linkage between requirements and test cases

### 2. Test Runner Agent

#### Purpose
The Test Runner Agent orchestrates test execution, maintains test state, generates comprehensive reports, and makes intelligent decisions about test flow.

#### Core Responsibilities

##### A. Test Orchestration
- Navigate through test plans systematically
- Maintain execution context and state
- Coordinate with other agents for task execution

##### B. Step Interpretation and Decomposition
- **Understand Intent**: Comprehend what each test step aims to achieve
- **Action Planning**: Break down high-level steps into executable actions
- **Delegated Adaptation**: Produce high-level actions while deferring helper behaviors (scroll, wait, retries) to the Action Agent
- **Intent-Aware Execution**: Skip heavy verification for `setup` steps and consolidate `group_assert` validations into a single evidence-gathering prompt
- **Visual Grounding**: Attach the initial browser screenshot and reuse the most recent after-step image when interpreting subsequent steps so planning decisions reflect the actual UI state.
- **Timeline Awareness**: Supply the current, previous, and next step summaries—plus the final step of the last completed test case when rolling into a new one—so the interpreter understands what has already happened.
- **Context Packaging**: Provide the Action Agent with recent history, plan/case metadata, decomposed instructions, and the selected screenshot so Computer Use has all necessary signals (including when it can safely skip navigation).

##### C. Report Management
- **Living Documentation**: Maintain real-time test execution reports
- **Evidence Collection**: Gather screenshots, logs, and execution details
- **Bug Reporting**: Generate detailed bug reports for failures
- **Computer Use Traceability**: Persist the conversation transcript, response IDs, and instrumented browser calls for each step.

##### D. Intelligent Decision Making
- **Failure Analysis**: Determine if failures are blockers or can be continued
- **Test Flow Control**: Decide whether to continue, skip, or abort based on results
- **Recovery Strategies**: Attempt intelligent recovery from non-critical failures

#### Execution Workflow
```
1. Initialize Test Report
2. For each Test Case:
   a. Evaluate test case objective and context
   b. For each Step:
      i. Interpret step requirements
      ii. Plan necessary actions
      iii. Execute actions sequentially via Action Agent
      iv. Validate results
      v. Update report with results
   c. On failure:
      i. Analyze failure severity
      ii. Generate bug report if needed
      iii. Determine if test case can continue
   d. Decide on next test case execution
3. Finalize and publish test report
```

#### Failure Handling Matrix
| Failure Type | Severity | Test Case Impact | Test Plan Impact |
|--------------|----------|------------------|------------------|
| Element Not Found | High | Stop if critical | Continue unless dependency |
| Assertion Failed | High | Stop test case | Continue |
| Navigation Error | Critical | Stop test case | Evaluate dependencies |
| Timeout | Medium | Retry or continue | Continue |
| Visual Mismatch | Low | Log and continue | Continue |

### 3. Action Agent

#### Purpose
The Action Agent executes browser interactions on behalf of the Test Runner. It combines visual analysis, grid-based coordinate refinement, and the OpenAI Computer Use tool to deliver human-like actions while enforcing project safety policies.

#### Core Responsibilities
- **Computer Use Orchestration**: Drive the OpenAI computer-use model with rich context, manage multi-turn tool loops, and translate model output into concrete browser operations.
- **Visual Analysis & Grid Mapping**: When direct coordinate work is required, analyze screenshots to localise targets on the 60x60 grid and refine positions as needed.
- **Dynamic Adaptation**: Detect visibility gaps and inject helper behaviors (scrolls, waits, alternate strategies) so high-level instructions succeed without extra guidance from the Test Runner.
- **Action Execution**: Issue clicks, key presses, typing, scrolls, waits, and assertions through the browser driver, falling back to manual execution if the model omits critical payloads.
- **Navigation Short-Circuiting**: Accept `skip_navigation` actions when the Test Runner determines the target view is already present, returning success without invoking the Computer Use loop.
- **Mode Management**: Distinguish between execution steps and observe-only assertions, setting the appropriate policy before invoking the computer-use model.
- **Result Packaging**: Capture pre/post states, validation results, AI analysis, and raw computer-use turns for downstream reporting.

#### Supported Actions
1. **Navigation**: URL navigation, back/forward (performed directly without Computer Use).
2. **Computer Use-Driven Interactions**: Click, double-click, right-click, drag, hover, type, key press, wait, screenshot.
3. **Scrolling**: Vertical/horizontal scroll, scroll to element/by pixels.
4. **Validation**: Visual assertions, including observe-only confirmation steps.
5. **Advanced**: Composite flows that stitch together multiple computer-use turns with context reminders.
6. **Skip Navigation**: Acknowledge when the required page is already visible and return success without further interaction.

#### Key Design Principles
- **Computer Use First**: Default to the OpenAI model for stateful UI work, supplementing with synthetic payloads only when the model response is incomplete.
- **Safety by Construction**: Apply domain allowlists/blocklists, enforce observe-only modes, propagate safety identifiers, and stop on fail-fast safety checks.
- **Confirmation Avoidance**: Auto-resolve clarification questions from the model and remind it of the current interaction mode to keep execution progressing without human babysitting.
- **Visual-First**: Maintain the grid/cv toolchain for fallback scenarios and coordinate verification.
- **High Observability**: Persist conversation history, screenshots, and computer-use turn metadata to support debugging.

#### Computer Use Workflow
1. **Goal Construction** – The Action Agent builds a natural-language goal describing the step, target, expected outcome, and an explicit interaction mode (`execute` vs `observe-only`). This message is combined with the fresh screenshot and a context block (plan/case names, step number, current URL, safety identifier).
2. **Model Turn Handling** – Each computer_call is converted into a `ComputerToolTurn`. The agent canonicalises action types, enforces the allowed-action set for the current mode, and rejects unsupported navigation attempts.
3. **Policy Enforcement** – Stateful actions consult the configured allow/block domain lists and respect test-run safety identifiers. Assertion steps supply an observe-only allowlist so the model cannot mutate page state.
4. **Execution & Fallbacks** – If the model omits required payloads (e.g., `keys` for a keypress or `text` for typing), the agent synthesises the missing data from test instructions to ensure the browser command executes or fails loudly.
5. **Clarification Guardrails** – When the model replies with confirmation questions during execute mode, the Action Agent automatically acknowledges with a generic “Yes, proceed” follow-up and resubmits the screenshot, keeping the loop moving.
6. **Trace Capture** – After every turn the agent records screenshots, current URL, latency, metadata, and aggregated response IDs for audit trails and reporting.
7. **Loop Detection** – The agent fingerprints each computer-use turn (action type, coordinates, payload) and watches for repeated signatures with unchanged screenshots. After three identical loops it raises a structured `loop_detected` failure so the Test Runner can replan or abort without wasting additional turns.

#### Post-action evidence

A Computer Use invocation owns one current full frame. Each dispatch invalidates
the preceding frame, even within a batch. Only a capture started after that
dispatch finishes may publish for its action. Identity includes the session,
driver, action generation and capture start, independent of pixel equality.
Record viewport and image dimensions separately. A geometry change requires a
new full reference and invalidates earlier crop coordinates.

Use the last eligible capture for the turn record, provider feedback, Action Agent
after-state, runner evidence, CLI promotion and next exploration assessment.
Provider crops and scaled images are derivatives. They never replace the caller's
full frame. A screenshot request gets fresh pixels without a stabilization delay.
Preserve explicit waits and the configured delay after input. The first OpenAI
request can include an available full image at original detail. Continuations
keep the provider's conversation and tool identities.

When capture fails, preserve the executed actions, stop the batch and report
unverified evidence with no current path. Neither a previous image nor a retry
can establish what happened. Test and replay still require an independent
expected-outcome verdict. Unchanged pixels alone imply neither success nor failure.

Emit monotonic timings with command, optional run, provider attempt, action and
source capture identifiers in existing logs. Command elapsed time includes
background work through terminal state. Nested intervals overlap. Omit screen
contents, instruction text and credentials from timing records. Unknown costs
and unobserved application response times remain unknown.

#### Local observation

One driver owns the observation policy for its session or batch. The opt-in
path serializes each capture burst from preflight through dispatch to the
selected full PNG. Independent screenshot commands wait their turn. Status
polls read published evidence. A burst keeps at most three timestamped
frames from one target and geometry, with no producer running while idle.
A session change, resize or shutdown invalidates outstanding work.

Compare a fresh preflight with the full image used for planning. Reject
obsolete input on a material change, including a changed target inside a
provider patch. Discard remaining queued coordinates when the layout
changes. After dispatch, wait for a relevant change and a quiet interval,
or exhaust the smaller of the observation and command budgets. Report
stable, unchanged, timeout or capture failure separately from the semantic
verdict. Only the selected image enters evidence or model feedback.
Preserve explicit waits. Never redispatch after uncertain delivery.

Use a persistent X11 capture connection within a burst on a supported
single display, and spaced on-demand PNG reads for mobile. Other desktop
combinations keep single capture and the configured delay. Turning local
observation off restores the original behavior for new sessions.

#### Explicit input and interruptible control

A direct `act` may opt in to an exact grammar for navigation keys and
vertical scrolling. Only an unmodified literal instruction in execute mode,
on a supported focused surface with local observation, is eligible. Bind
the input to the original focus, device and planning image. Recheck all
three under the observation owner. Feed one authorized turn through the
same constraints, dispatch, evidence and driver action recording as a
model turn. Do not replan after a failed preflight or uncertain dispatch.
Keep natural language, other surfaces, restricted policies, interpolated
instructions and test verdicts on their existing paths.

For streamed responses, prepare data locally while waiting. The completed
response is the only authority for calls. Reject failed, incomplete or
duplicate output before dispatch. Preserve provider call IDs and safety
acknowledgements. Discard a cancelled connection and any queued output.

Keep the realtime experiment outside ordinary CLI sessions. A generated
screen and an explicit typed command or synthesized speech fixture go to
the public API only on request. The operator can stop, redirect or resume.
Invalidate pending work before cancellation, release held inputs and
observe anew on resume. The pilot may operate the fixture only. A bounded
visual classifier has no input or verdict authority.

#### Safety & Observation Modes
- **Execute Mode** – Used for interaction steps. All stateful actions are permitted unless blocked by domain policy. The agent injects reminders that the model must perform the action without pausing for approval.
- **Observe-Only Mode** – Applied automatically to assertion steps. Only passive actions (`screenshot`, `wait`, `scroll`) are allowed; any attempt to click or type is rejected and logged as policy violations.
- **Safety Identifiers** – Stable identifiers (derived from run/test/case context) are forwarded with every request so OpenAI safety systems can correlate the session.
- **Fail-Fast Safety** – Pending safety checks returned by the model abort the loop immediately, logging the event and surfacing it to the Test Runner.

#### Reporting & Telemetry
- The Action Agent streams conversation history, response IDs, and AI analysis back to the Test Runner, which embeds them in action logs, reports, and bug artifacts.
- Instrumented browser calls (screenshots, key presses, scrolls) are captured per action, enabling replay-style diagnostics alongside the computer-use transcript.

## Inter-Agent Communication

### Communication Patterns
1. **Request-Response**: Synchronous communication for immediate actions
2. **Event-Driven**: Asynchronous updates for state changes
3. **Shared State**: Centralized state management for test execution context

### Message Flow Example
```
Test Runner → Action Agent: "Click on 'Add to Cart' button"
Action Agent → Test Runner: {success: true, screenshot: "...", details: {...}}
Test Runner → Report: Update step status and evidence
```

### Error Propagation
- Agents provide detailed error information
- Errors include context, screenshots, and recovery suggestions
- Test Runner makes final decisions on error handling

## Design Principles

### 1. Single Responsibility
Each agent has a clearly defined domain and doesn't overlap with others.

### 2. Loose Coupling
Agents interact through well-defined interfaces, not implementation details.

### 3. High Cohesion
Related functionality is grouped within the same agent.

### 4. Fault Tolerance
System continues functioning even if individual actions fail.

### 5. Observability
Every decision and action is logged and traceable.

### 6. Extensibility
New agents or capabilities can be added without major refactoring.
