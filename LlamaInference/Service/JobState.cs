namespace LlamaInference.Service;

internal enum JobState
{
    Pending,
    InProgress,
    Failed,
    Cancelled,
    Complete
}