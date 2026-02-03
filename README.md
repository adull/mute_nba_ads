# mute_nba_ads

This is a project I made to determine whether audio is an nba game or an ad. `ad_game_cnn.pt` was created by running `python3 label.py` while watching an nba stream. I would press `a` when there was audio stream containing advertisements, and `g` when the audio stream was that of an nba game.

That generated a bunch of .wav files in `./labeled_audio/ad` + `./labeled_audio/game`. Then I used `python3 train_cnn.py` based on this training data to generate `ad_game_cnn.pt`. `predict_stream.py` uses `ad_game_cnn.pt` to predict if audio is nba game or ad. If it's an ad we mute the system audio but continue to receive audio data via [Background Music](https://github.com/kyleneideck/BackgroundMusic) so that when the ad breaks end we are able to detect this and unmute system audio.

[Blog post](https://abdelrazaq.com/blog/creating-an-ad-blocker-for-cracked-nba-streams/)