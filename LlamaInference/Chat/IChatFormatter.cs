using System.Collections.Generic;

namespace LlamaInference.Chat;

public interface IChatFormatter
{
    string Format(List<ChatMessage> chat);
    List<byte[]> GetImages(List<ChatMessage> chat);
}