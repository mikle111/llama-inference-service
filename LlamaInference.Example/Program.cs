using LLama.Common;
using LLama;
using LLama.Native;
using LlamaInference.Chat;
using LlamaInference.Service;
using Microsoft.Extensions.Logging.Abstractions;

namespace LlamaInference.Example;

class Program
{
    static async Task Main(string[] args)
    {
        //Load models
        const string modelPath = "Ministral-3-8B-Instruct-2512-Q4_K_M.gguf";
        const string imageModelPath = "Ministral-3-8B-Instruct-2512-BF16-mmproj.gguf";
        var modelParams = new ModelParams(modelPath)
        {
            ContextSize = 1000,
            GpuLayerCount = 40
        };
        using var model = LLamaWeights.LoadFromFile(modelParams);
        var imageModelParams = MtmdContextParams.Default();
        imageModelParams.UseGpu = true;
        var imageModel = await MtmdWeights.LoadFromFileAsync(imageModelPath, model, imageModelParams);

        //Create LlamaInferenceService
        const int maxBatchSize = 4;
        var inferenceService = new LlamaInferenceService(model, imageModel, modelParams, maxBatchSize, NullLogger<LlamaInferenceService>.Instance);
        var cts = new CancellationTokenSource();
        var serviceStoppingToken = cts.Token;
        var serviceRunTask = inferenceService.Run(serviceStoppingToken);

        //Simple inference
        var response = await inferenceService.Generate("How are you today, Mistral?", maxNewTokens: 100);
        Console.WriteLine(response);

        //Streaming inference
        await foreach (var responsePart in inferenceService.GenerateStream("How are you today, Mistral?", maxNewTokens: 100))
        {
            Console.Write(responsePart);
        }

        //Chat
        var imageBytes = await File.ReadAllBytesAsync("cheese_quest.jpeg");
        var chat = new List<ChatMessage>
        {
            new(ChatRole.System, "Follow user's instructions."),
            new(ChatRole.User, "How to get to the cheese?", [imageBytes])
        };
        var chatFormatter = new MistralChatFormatter();

        //Simple inference with chat
        response = await inferenceService.Generate(chat, chatFormatter, maxNewTokens: 700, ct: CancellationToken.None);
        Console.WriteLine(response);

        //Streaming inference with chat
        await foreach (var responsePart in inferenceService.GenerateStream(chat, chatFormatter, maxNewTokens: 700, ct: CancellationToken.None))
        {
            Console.Write(responsePart);
        }

        await cts.CancelAsync();
        await serviceRunTask;
    }
}