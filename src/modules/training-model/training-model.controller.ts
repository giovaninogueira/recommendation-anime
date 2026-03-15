import { Controller, Post, Sse } from '@nestjs/common';
import { OnEvent } from '@nestjs/event-emitter';
import { Observable, Subject } from 'rxjs';
import { TrainingModelService } from './training-model.service';

@Controller('training')
export class TrainingModelController {
  // Subject que emite eventos SSE para o frontend
  private progress$ = new Subject<MessageEvent>();

  constructor(private readonly trainingService: TrainingModelService) {}

  // recebe os eventos emitidos pelo TrainingModelService e repassa para o SSE
  @OnEvent('training.progress')
  onProgress(data: object) {
    this.progress$.next({ data } as MessageEvent);
  }

  @OnEvent('training.done')
  onDone() {
    this.progress$.next({ data: { done: true } } as MessageEvent);
  }

  // inicia o treino em background — responde imediatamente sem bloquear
  @Post('start')
  start() {
    if (this.trainingService.isTraining) {
      return { message: 'Treino já está em andamento.' };
    }

    void this.trainingService.train();
    return { message: 'Treino iniciado.' };
  }

  // endpoint SSE — o frontend conecta aqui e recebe loss/accuracy em tempo real
  @Sse('progress')
  progress(): Observable<MessageEvent> {
    return this.progress$.asObservable();
  }
}
