class ObservationConstruction:
    def __init__(self, idx_start_obs: int, idx_end_obs: int, obs_freq: int):
        """
        Initialize the observation construction class.
        Args:
            idx_start_obs (int): start index for observations
            idx_end_obs (int): end index for observations
            obs_freq (int): frequency of observations
        """
        self.idx_start_obs = idx_start_obs
        self.idx_end_obs = idx_end_obs
        self.obs_freq = obs_freq
        self.idx_t_obs = list(range(idx_start_obs, idx_end_obs + 1, obs_freq))
        self.Nt_obs = len(self.idx_t_obs)

    def print_info(self, log_file: str = None):
        """
        Print the observation construction information.
        Args:
            log_file (str): file to log the information
        """
        info_lines = [
            f"Observation construction: {self.idx_start_obs}, {self.idx_end_obs}, {self.obs_freq}",
            f"Number of observations: {self.Nt_obs}",
            f"Observation indices: {self.idx_t_obs}"
        ]
        if log_file:
            with open(log_file, "a") as f:
                for line in info_lines:
                    f.write(line + "\n")
        else:
            for line in info_lines:
                print(line)
