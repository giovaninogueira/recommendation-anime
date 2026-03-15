import { Body, Controller, Get, Post, Query } from '@nestjs/common';
import { RecommendationService } from './recommendation.service';

@Controller()
export class RecommendationController {
  constructor(private readonly service: RecommendationService) {}

  @Post('users')
  createUser(@Body('name') name: string) {
    return this.service.createUser(name);
  }

  @Get('animes')
  searchAnimes(@Query('search') search: string) {
    if (!search || search.length < 2) return [];
    return this.service.searchAnimes(search);
  }

  @Post('recommendations/predict')
  predict(
    @Body('watchedAnimes') watchedAnimes: { animeId: number; rating: number }[],
  ) {
    return this.service.predict(watchedAnimes);
  }
}
