using System.Text;
using LlamaInference.Chat;

namespace LlamaInference.Example;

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
                default:
                    throw new ArgumentOutOfRangeException();
            }
        }
        return sb.ToString();
    }
}