import { Component } from '@angular/core';
import { ChatService } from './services/chat.service';

interface Message {
  sender: 'user' | 'bot';
  text: string;
}

@Component({
  selector: 'app-root',
  templateUrl: './app.component.html',
  styleUrls: ['./app.component.scss']
})
export class AppComponent {
  title = 'AI Engineering Sandbox';
  messages: Message[] = [];
  userInput = '';
  isLoading = false;


  constructor(private chatService: ChatService) {}

  sendMessage(): void {
    const input = this.userInput.trim();
    if (!input || this.isLoading) {
      return;
    }
    this.messages.push({ sender: 'user', text: input });
    this.userInput = '';
    this.isLoading = true;
    
    this.chatService.sendMessage(input).subscribe({
      next: (res: any) => {
        console.log('Response received:', res);
        const reply = res?.answer ?? 'No Answer.';
        this.messages.push({ 
          sender: 'bot', 
          text: reply
        });
        this.isLoading = false;
      },
      error: (error) => {
        console.error('Error contacting server:', error);
        this.messages.push({ sender: 'bot', text: `Error: ${error.message || 'Server connection failed'}` });
        this.isLoading = false;
      }
    });
  }
}