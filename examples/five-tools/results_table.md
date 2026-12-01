| Tool | Route | Who turns the run into text | Judge calls | Tool names | Arguments | Tool results | Long result kept | User message | Final reply |
|---|---|---|---|---|---|---|---|---|---|
| DeepEval | TaskCompletionMetric, test case with tools_called | tool | 2 | yes | yes | yes | all | yes | yes |
| DeepEval | TaskCompletionMetric, traced agent (@observe) | tool | 2 | yes | yes | yes | all | yes | yes |
| Inspect | model_graded_qa(), default settings | tool | 1 | **no** | **no** | **no** | none | yes | yes |
| Inspect | model_graded_qa(include_history=True) | tool | 1 | yes | yes | yes | all | yes | yes |
| Opik | AgentTaskCompletionJudge (we passed the whole run as JSON) | you | 2 | yes | yes | yes | all | yes | yes |
| Opik | TrajectoryAccuracy (we passed both steps in full) | you, in Opik's step format | 1 | yes | yes | yes | all | yes | yes |
| Phoenix | ToolInvocationEvaluator | you | 1 | yes | yes | **no** | none | yes | **no** |
| Phoenix | ToolResponseHandlingEvaluator | you | 1 | yes | yes | yes | all | yes | yes |
| Phoenix | ToolSelectionEvaluator | you | 1 | yes | yes | **no** | none | yes | **no** |
| promptfoo | trajectory:goal-success (reads the OpenTelemetry trace) | tool | 1 | yes | **no** | **no** | none | **no** | yes |
| promptfoo | llm-rubric | tool | 1 | **no** | **no** | **no** | none | **no** | yes |
