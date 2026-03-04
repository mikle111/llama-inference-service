using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;
using LLama;
using LLama.Batched;
using LLama.Native;
using LLama.Sampling;

namespace LlamaInference.Service;

internal sealed class Job : IDisposable
{
    public JobState JobState { get; private set; } = JobState.Pending;
    public int MaxNewTokens => _maxNewTokens;
        
    private readonly string _prompt;
    private readonly List<byte[]>? _images;
    private readonly int _maxNewTokens;
    private readonly float _temperature;
    private readonly TaskCompletionSource<string>? _taskCompletionSource;
    private readonly ChannelWriter<string>? _resultsWriter;
    private readonly CancellationTokenSource _cancellationTokenSource;
        
    private Conversation? _conversation;
    private ISamplingPipeline? _sampler;
    private StreamingTokenDecoder? _decoder;
    private SafeLlamaModelHandle.Vocabulary? _vocab;
        
    private bool IsStreaming => _resultsWriter != null;
    private int _numGeneratedTokens;
    private bool _disposed;

    public Job(string prompt, List<byte[]>? images, int maxNewTokens, float temperature, TaskCompletionSource<string> taskCompletionSource, CancellationTokenSource cancellationTokenSource)
    {
        _prompt = prompt;
        _images = images;
        _maxNewTokens = maxNewTokens;
        _temperature = temperature;
        _taskCompletionSource = taskCompletionSource;
        _cancellationTokenSource = cancellationTokenSource;
    }
        
    public Job(string prompt, List<byte[]>? images, int maxNewTokens, float temperature, ChannelWriter<string> resultsWriter, CancellationTokenSource cancellationTokenSource)
    {
        _prompt = prompt;
        _images = images;
        _maxNewTokens = maxNewTokens;
        _temperature = temperature;
        _resultsWriter = resultsWriter;
        _cancellationTokenSource = cancellationTokenSource;
    }

    public void Start(BatchedExecutor executor)
    {
        if (JobState != JobState.Pending)
        {
            throw new InvalidOperationException($"{JobState} - {nameof(Start)}");
        }
            
        if (_cancellationTokenSource.IsCancellationRequested)
        {
            Cancel();
            return;
        }
            
        var conversation = executor.Create();
        if (_images == null || _images.Count == 0)
        {
            conversation.Prompt(_prompt, addBos: false, special: true);
        }
        else
        {
            if (executor.ClipModel == null)
            {
                Fail("Image model is not loaded");
                return;
            }
                
            var imageEmbeddings = _images.Select(x => executor.ClipModel!.LoadMedia((ReadOnlySpan<byte>)x)).ToArray();
            conversation.Prompt(_prompt, imageEmbeddings, addBos: false);
        }
        var sampler = new DefaultSamplingPipeline
        {
            Temperature = _temperature
        };
        var decoder = new StreamingTokenDecoder(executor.Context);
        var vocab = executor.Context.NativeHandle.ModelHandle.Vocab;
            
        _conversation = conversation;
        _sampler = sampler;
        _decoder = decoder;
        _vocab = vocab;
        JobState = JobState.InProgress;
    }

    public void Sample()
    {
        if (JobState != JobState.InProgress)
        {
            throw new InvalidOperationException($"{JobState} - {nameof(Sample)}");
        }

        if (_cancellationTokenSource.IsCancellationRequested)
        {
            Cancel();
            return;
        }

        if (_conversation!.RequiresSampling == false)
        {
            return;
        }
            
        var token = _conversation!.Sample(_sampler!);
                
        if (token.IsEndOfGeneration(_vocab!))
        {
            Complete();
        }
        else
        {
            AcceptToken(token);
        }
    }

    public void Fail(string reason)
    {
        if (JobState != JobState.InProgress)
        {
            throw new InvalidOperationException($"{JobState} - {nameof(Fail)}");
        }
        JobState = JobState.Failed;
        if (IsStreaming)
        {
            _resultsWriter!.Complete(new Exception(reason));
        }
        else
        {
            _taskCompletionSource!.SetException(new Exception(reason));
        }
    }
        
    private void Cancel()
    {
        if (JobState != JobState.Pending && JobState != JobState.InProgress)
        {
            throw new InvalidOperationException($"{JobState} - {nameof(Cancel)}");
        }
        JobState = JobState.Cancelled;
        if (IsStreaming)
        {
            _resultsWriter!.Complete(new TaskCanceledException());
        }
        else
        {
            _taskCompletionSource!.SetCanceled();
        }
    }

    private void Complete()
    {
        if (JobState != JobState.InProgress)
        {
            throw new InvalidOperationException($"{JobState} - {nameof(Complete)}");
        }
        JobState = JobState.Complete;
        if (IsStreaming)
        {
            _resultsWriter!.Complete();
        }
        else
        {
            _taskCompletionSource!.SetResult(_decoder!.Read());
        }
    }

    private void AcceptToken(LLamaToken token)
    {
        if (JobState != JobState.InProgress)
        {
            throw new InvalidOperationException($"{JobState} - {nameof(AcceptToken)}");
        }
        _decoder!.Add(token);
        if (IsStreaming)
        {
            var part = _decoder.Read();
            _resultsWriter!.TryWrite(part);
        }
        _sampler!.Accept(token);
        _conversation!.Prompt(token);
        _numGeneratedTokens += 1;

        if (_numGeneratedTokens == _maxNewTokens)
        {
            Complete();
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _cancellationTokenSource.Dispose();
        _conversation?.Dispose();
        _sampler?.Dispose();
        _conversation = null;
        _sampler = null;
        _decoder = null;
        _disposed = true;
    }
}