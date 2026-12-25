# Home-manager module for Pony Speak speech-to-text
#
# Provides a systemd user service for autostart.
# Usage: imports = [ pony-speak.homeManagerModules.default ];
#        services.ponySpeak.enable = true;
{
  config,
  lib,
  pkgs,
  ...
}:
let
  cfg = config.services.ponySpeak;
in
{
  options.services.ponySpeak = {
    enable = lib.mkEnableOption "Pony Speak speech-to-text user service";

    package = lib.mkOption {
      type = lib.types.package;
      defaultText = lib.literalExpression "pony-speak.packages.\${system}.pony-speak";
      description = "The Pony Speak package to use.";
    };
  };

  config = lib.mkIf cfg.enable {
    systemd.user.services.ponySpeak = {
      Unit = {
        Description = "Pony Speak speech-to-text";
        After = [ "graphical-session.target" ];
        PartOf = [ "graphical-session.target" ];
      };
      Service = {
        ExecStart = "${cfg.package}/bin/pony-speak";
        Restart = "on-failure";
        RestartSec = 5;
      };
      Install.WantedBy = [ "graphical-session.target" ];
    };
  };
}
