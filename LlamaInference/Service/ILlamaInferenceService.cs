using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

namespace LlamaInference.Service;

public interface ILlamaInferenceService
{
    Task Run(CancellationToken stoppingToken);

    Task<string> Generate(string prompt,
        List<byte[]>? images = null,
        int maxNewTokens = 100,
        float temperature = 0.1f,
        CancellationToken ct = default);

    IAsyncEnumerable<string> GenerateStream(string prompt, 
        List<byte[]>? images = null,
        int maxNewTokens = 100, 
        float temperature = 0.1f, 
        CancellationToken ct = default);
}