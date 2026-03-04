# LlamaInference

A batched inference service built on top of [LLamaSharp](https://github.com/SciSharp/LLamaSharp) for efficient multi-modal LLM inference with support for text and images.

## Features

- **Batched Inference**: Process multiple requests concurrently with configurable batch sizes
- **Multi-modal Support**: Handle both text and image inputs using vision-capable models
- **Streaming & Non-streaming**: Support for both streaming and complete response generation
- **Chat API**: Built-in chat message formatting with customizable formatters
- **Async/Await**: Fully asynchronous API using modern C# patterns

## Quick Start

### Add backend (ex. CUDA)

```
<PackageReference Include="LLamaSharp.Backend.Cuda12" Version="0.26.0" />
```

### Load model and create LlamaInferenceService

```csharp
using LLama.Common;
using LLama;
using LLama.Native;
using LlamaInference.Service;
using Microsoft.Extensions.Logging.Abstractions;

// Load models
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

// Create inference service
const int maxBatchSize = 4;
var inferenceService = new LlamaInferenceService(
    model,
    imageModel,
    modelParams,
    maxBatchSize,
    NullLogger<LlamaInferenceService>.Instance
);

// Start the service
var cts = new CancellationTokenSource();
var serviceRunTask = inferenceService.Run(cts.Token);
```

### Simple Text Generation

```csharp
var response = await inferenceService.Generate(
    "How are you today, Mistral?",
    maxNewTokens: 100
);
Console.WriteLine(response);
```

### Streaming Generation

```csharp
await foreach (var responsePart in inferenceService.GenerateStream(
    "How are you today, Mistral?",
    maxNewTokens: 100))
{
    Console.Write(responsePart);
}
```

### Chat with Images

```csharp
using LlamaInference.Chat;

// Load image
var imageBytes = await File.ReadAllBytesAsync("cheese_quest.jpeg");

// Create chat messages
var chat = new List<ChatMessage>
{
    new(ChatRole.System, "Follow user's instructions."),
    new(ChatRole.User, "How to get to the cheese?", [imageBytes])
};

// Create a chat formatter (customize for your model)
var chatFormatter = new MistralChatFormatter();

// Generate response
var response = await inferenceService.Generate(
    chat,
    chatFormatter,
    maxNewTokens: 700
);
Console.WriteLine(response);
```

### Streaming Chat

```csharp
await foreach (var responsePart in inferenceService.GenerateStream(
    chat,
    chatFormatter,
    maxNewTokens: 700))
{
    Console.Write(responsePart);
}
```

### Cleanup

```csharp
await cts.CancelAsync();
await serviceRunTask;
```

## Custom Chat Formatters

Implement `IChatFormatter` to support different model chat templates:

```csharp
public interface IChatFormatter
{
    string Format(List<ChatMessage> chat);
    List<byte[]> GetImages(List<ChatMessage> chat);
}
```

Example formatter for Mistral models:

```csharp
public class MistralChatFormatter : IChatFormatter
{
    private const string MediaMarker = "<__media__>";

    public List<byte[]> GetImages(List<ChatMessage> chat)
    {
        return chat
            .Where(x => x.Images != null)
            .SelectMany(x => x.Images!)
            .ToList();
    }

    public string Format(List<ChatMessage> chat)
    {
        var sb = new StringBuilder();
        for (var messageIndex = 0; messageIndex < chat.Count; messageIndex++)
        {
            var message = chat[messageIndex];
            switch (message.Role)
            {
                case ChatRole.System:
                    sb.Append("<s>[SYSTEM_PROMPT]");
                    sb.Append(message.Text);
                    sb.Append("[/SYSTEM_PROMPT]");
                    break;
                case ChatRole.User:
                    sb.Append("[INST]");
                    if (message.Images != null)
                    {
                        for (var i = 0; i < message.Images.Count; i++)
                        {
                            sb.Append(MediaMarker);
                        }
                    }
                    sb.Append(message.Text);
                    sb.Append("[/INST]");
                    break;
                case ChatRole.Assistant:
                    sb.Append(message.Text);
                    if (messageIndex < chat.Count - 1)
                    {
                        sb.Append("</s>");
                    }
                    break;
            }
        }
        return sb.ToString();
    }
}
```

## Links

- [LLamaSharp](https://github.com/SciSharp/LLamaSharp)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
