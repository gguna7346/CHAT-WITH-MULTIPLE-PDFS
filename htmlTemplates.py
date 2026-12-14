css = '''
<style>
.chat-message {
    padding: 1.5rem; border-radius: 0.5rem; margin-bottom: 1rem; display: flex
}
.chat-message.user {
    background-color: #2b313e
}
.chat-message.bot {
    background-color: #475063
}
.chat-message .avatar {
  width: 20%;
}
.chat-message .avatar img {
  max-width: 78px;
  max-height: 78px;
  border-radius: 50%;
  object-fit: cover;
}
.chat-message .message {
  width: 80%;
  padding: 0 1.5rem;
  color: #fff;
}
.chat-message .message .citation-block {
  margin-top: 1rem;
  padding: 0.85rem 1rem;
  border: 1px solid rgba(255, 255, 255, 0.2);
  border-radius: 0.6rem;
  background: rgba(18, 24, 38, 0.45);
  backdrop-filter: blur(8px);
}
.chat-message .message .citation-details {
  color: #f5f7ff;
}
.chat-message .message .citation-details summary {
  cursor: pointer;
  font-weight: 600;
  color: #8bb4ff;
  user-select: none;
}
.chat-message .message .citation-count {
  background: rgba(139, 180, 255, 0.2);
  color: #b0cdff;
  font-size: 0.82rem;
  padding: 2px 7px;
  border-radius: 10px;
  margin-left: 5px;
}
.chat-message .message .citation-list {
  margin-top: 0.75rem;
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}
.chat-message .message .citation-item {
  padding: 0.55rem 0.75rem;
  border-left: 3px solid #4a88ff;
  background: rgba(255, 255, 255, 0.05);
  border-radius: 0.4rem;
  font-size: 0.88rem;
  line-height: 1.5;
  color: #e4eaf5;
}
'''


bot_template = '''
<div class="chat-message bot">
    <div class="avatar">
        <img src="https://i.ibb.co/cN0nmSj/Screenshot-2023-05-28-at-02-37-21.png" style="max-height: 78px; max-width: 78px; border-radius: 50%; object-fit: cover;">
    </div>
    <div class="message">{{MSG}}</div>
</div>
'''

user_template = '''
<div class="chat-message user">
    <div class="avatar">
        <img src="https://i.ibb.co/rdZC7LZ/Photo-logo-1.png">
    </div>    
    <div class="message">{{MSG}}</div>
</div>
'''