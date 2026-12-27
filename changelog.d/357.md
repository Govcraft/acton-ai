### Fixed

- What a person writes with a no, to a tool call or to a setting the model proposed, is now cleaned of every key and token the runtime knows at that moment. Before, the approval desk did not know the tokens of a ChatGPT sign-in, and the settings tool only knew the ones from when it started. Such a token went on to the model and, for a tool call, into the turn's record.
