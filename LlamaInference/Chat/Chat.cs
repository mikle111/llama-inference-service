using System.Collections.Generic;

namespace LlamaInference.Chat;

public class ChatMessage
{
    public ChatMessage(ChatRole role, string text, List<byte[]>? images = null)
    {
        Role = role;
        Text = text;
        Images = images;
    }

    public ChatRole Role { get; }
    public string Text { get; }
    public List<byte[]>? Images { get; }
}