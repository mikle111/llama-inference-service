using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;
using LLama;
using LLama.Abstractions;
using LLama.Batched;
using LLama.Native;
using Microsoft.Extensions.Logging;

namespace LlamaInference.Service;

public sealed class LlamaInferenceService : ILlamaInferenceService
{
    private readonly LLamaWeights _model;
    private readonly MtmdWeights _imageModel;
    private readonly IContextParams _parameters;
    private readonly int _maxBatchSize;
    private readonly ILogger<LlamaInferenceService> _logger;
    private Channel<Job>? _pendingJobsChannel;
    private CancellationToken _stoppingToken;
    private bool _isRunning;

    public LlamaInferenceService(LLamaWeights model, MtmdWeights imageModel, IContextParams parameters, int maxBatchSize, ILogger<LlamaInferenceService> logger)
    {
        _model = model;
        _imageModel = imageModel;
        _parameters = parameters;
        _maxBatchSize = maxBatchSize;
        _logger = logger;
    }

    public async Task Run(CancellationToken stoppingToken)
    {
        if (_isRunning)
        {
            throw new InvalidOperationException("LlamaInferenceService already running");
        }
        
        _stoppingToken = stoppingToken;
        _pendingJobsChannel = Channel.CreateBounded<Job>(new BoundedChannelOptions(_maxBatchSize)
        {
            FullMode = BoundedChannelFullMode.Wait,
            SingleReader = true,
            SingleWriter = false
        });
        _stoppingToken.Register(() => _pendingJobsChannel.Writer.Complete());
        _isRunning = true;

        try
        {
            while (await _pendingJobsChannel.Reader.WaitToReadAsync(_stoppingToken))
            {
                var batch = new List<Job>();
                while (batch.Count < _maxBatchSize && _pendingJobsChannel.Reader.TryRead(out var job))
                {
                    batch.Add(job);
                }

                try
                {
                    await ProcessBatch(batch);
                }
                catch (Exception e)
                {
                    _logger.LogError(e, "Error processing batch");
                }
            }
        }
        catch (TaskCanceledException)
        {
        }
        finally
        {
            _logger.LogInformation("LlamaInferenceService is stopping");
            _isRunning = false;
        }
    }

    public async IAsyncEnumerable<string> GenerateStream(string prompt, 
        List<byte[]>? images = null,
        int maxNewTokens = 100, 
        float temperature = 0.1f,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        if (!_isRunning)
        {
            throw new InvalidOperationException("LlamaInferenceService not running");
        }
        
        var cts = CancellationTokenSource.CreateLinkedTokenSource(ct, _stoppingToken);
        ct = cts.Token;
        var jobResultPartsChannel = Channel.CreateUnbounded<string>(new UnboundedChannelOptions
        {
            SingleReader = true,
            SingleWriter = true
        });
        using var job = new Job(prompt, images, maxNewTokens, temperature, jobResultPartsChannel, cts);
        await _pendingJobsChannel!.Writer.WriteAsync(job, ct);

        while (await jobResultPartsChannel.Reader.WaitToReadAsync(ct))
        {
            while (jobResultPartsChannel.Reader.TryRead(out var jobResultPart))
            {
                yield return jobResultPart;
            }
        }
    }

    public async Task<string> Generate(string prompt,
        List<byte[]>? images = null, 
        int maxNewTokens = 100,
        float temperature = 0.1f, 
        CancellationToken ct = default)
    {
        if (!_isRunning)
        {
            throw new InvalidOperationException("LlamaInferenceService not running");
        }
        
        var cts = CancellationTokenSource.CreateLinkedTokenSource(ct, _stoppingToken);
        ct = cts.Token;
        var taskCompletionSource = new TaskCompletionSource<string>();
        using var job = new Job(prompt, images, maxNewTokens, temperature, taskCompletionSource, cts);
        await _pendingJobsChannel!.Writer.WriteAsync(job, ct);
        return await taskCompletionSource.Task.WaitAsync(ct);
    }

    private async Task ProcessBatch(List<Job> batch)
    {
        using var executor = new BatchedExecutor(_model, _parameters, _imageModel);
        
        foreach (var job in batch)
        {
            job.Start(executor);
        }

        batch = batch.Where(x => x.JobState == JobState.InProgress).ToList();

        if (batch.Count == 0)
        {
            return;
        }
        
        var tokenCount = batch.Max(x => x.MaxNewTokens);

        for (var i = 0; i < tokenCount; i++)
        {
            var decodeResult = await executor.Infer(_stoppingToken);
            
            if (decodeResult == DecodeResult.NoKvSlot)
            {
                batch.FirstOrDefault(x => x.JobState == JobState.InProgress)?.Fail("The job was failed to free memory");
                continue;
            }

            if (decodeResult != DecodeResult.Ok)
            {
                var errorMessage = $"Error occurred while inferring: {decodeResult}";
                foreach (var job in batch.Where(job => job.JobState == JobState.InProgress))
                {
                    job.Fail(errorMessage);
                }
                throw new Exception(errorMessage);
            }
            
            foreach (var job in batch.Where(job => job.JobState == JobState.InProgress))
            {
                job.Sample();
            }

            if (batch.All(x => x.JobState != JobState.InProgress))
            {
                return;
            }
        }

        foreach (var job in batch.Where(job => job.JobState == JobState.InProgress))
        {
            job.Fail("LlamaInferenceService did not complete the job");
        }
    }
}