using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using LlamaInference.Service;

namespace LlamaInference.Chat;

public static class Extensions
{
    public static async Task<string> Generate(this LlamaInferenceService llamaInferenceService,
        List<ChatMessage> messages, IChatFormatter chatFormatter, int maxNewTokens = 100,
        float temp = 0.1f, CancellationToken ct = default)
    {
        return await llamaInferenceService.Generate(chatFormatter.Format(messages),
            chatFormatter.GetImages(messages),
            maxNewTokens,
            temp,
            ct);
    }

    public static IAsyncEnumerable<string> GenerateStream(this LlamaInferenceService llamaInferenceService,
        List<ChatMessage> messages, IChatFormatter chatFormatter, int maxNewTokens = 100,
        float temp = 0.1f, CancellationToken ct = default)
    {
        return llamaInferenceService.GenerateStream(chatFormatter.Format(messages),
            chatFormatter.GetImages(messages),
            maxNewTokens,
            temp,
            ct);
    }
}