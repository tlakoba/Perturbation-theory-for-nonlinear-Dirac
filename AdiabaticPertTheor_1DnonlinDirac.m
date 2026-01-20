% This code solves the equations for the adiabatic evolution of the parameters
% of the soliton of the 1D nonlinear Dirac equation affected by a specific perturbation:
% 
% i (psi1_t + psi2_x) + (|psi1|^2 - |psi2|^2 - 1) psi1 =   epspert * g(x) * psi1^*
% i (psi2_t + psi1_x) - (|psi1|^2 - |psi2|^2 - 1) psi1 = - epspert * g(x) * psi2^*
% where
% g(x) = sin(q1*x + q0).
% 
% This is Eq. 1 with the perturbation given by Eq. 68b of the paper
% "Adiabatic perturbation theory for the soliton of the nonlinear Dirac equation in 1D"
% by T.I. Lakoba.
% 
% The equations of the adiabatic perturbation theory are Eqs. 50(a-d) and Eq. 51 of the paper. 
% Before one solves them numerically, as explained in Sec. 5.3 of the paper and below in 
% this code, one has to set up inner products entering those equations on the numerical
% grid in the (omega, velocity)-plane. 
% 
% Note 1:
% The evolution equations implemented in this code are those of the "correct" perturbation
% theory, as defined in the discussion of Fig. 7 at the end of Sec. 7 of the paper. 
% That is, the "correct" theory uses the averaging over the fast time scale, thereby making
% the rhs's of the evolution equations to depend on the slow time scale only. 
% If one wishes to implement the equations of the "wrong" perturbation theory (again,
% as discussed at the end of Sec. 7), i.e. those without the averaging on the rhs's of
% Eqs. 50(a-d) and 51a, then one will need to account for the contribution of the {1,1} 2x2 block
% to the evolutions of the parameters in Eqs. 50(a-d) and the contribution of the {1,2} block
% to the evolution of the parameter in Eq. 51a. This will involve accounting for the factors
% e^{ +/- 2i phitilde }, where  phitilde  depends on the fast time, as defined in Eq. 51b. 
%
% Note 2:
% If one wishes to consider a different perturbation, one has to change this code in 
% at least two places. 
% First, immediately below, where parameters of  g(x)  are set.
% Second, right before the start of the Velocity-loop, where the form of the z-dependent
% part of the perturbation that follows from Eq. 69b, is coded in. 
% Finally, depending on what the counterpart of Eq. 69b will be, one may need to keep in mind
% that the averaging of the {1,1} and {1,2} 2x2 blocks of the matrix in Eq. 69b may give
% qualitatively different results (in terms of being zero versus nonzero).



clear all

% As explained in the preamble above, the perturbation (Eq. 68b) handled by this code is
% epspert * \vec{r} = epspert * g(x) * sigma3 * conj( psi_1, psi_2 )^T , with
%  g(x) = sin( q1*x + q0 ) = sin( q1*(z/gamma + Xcent) + q0 );
%  see Eqs. 13b and 57.
% The specific parameters of g(x) are those used in Fig. 7. 
epspert = 0.02;   
q1 = 2*pi*5/64;  
q0 = pi/2 + 0;


% Range of spatial variable z (Eq. 13b) over which components of the soliton are defined: 
zmin = -60; 
dz = 0.0125;
zmax = -zmin - dz;
z = zmin : dz : zmax;     % z is related to x by Eq. 13b
Nz = length(z);

% The associated vector of wavenumbers for the purpose of computing derivatives with FFT:
dk = 2*pi/(2*abs(zmin));
kvec = [0:Nz/2-1  -Nz/2:-1]*dk;

% All of the coefficients will be computed as functions of  W (omega)  and  V (velocity);
% see the paragraph after Eq. 60.  Their ranges are defined below.
% These ranges need to be adjusted so as to allow W and V to vary as the perturbation dictates.
% (E.g., one can first allow wide ranges but then narrow them if the evolution, computed
%  below in this code, shows that they vary sufficiently little. Narrowing the ranges will,
%  naturally, speed up this code.) 
% The ranges set up below are for the initial W = 0.9, initial V = 0.01,
% explicitly specified before the beginning of the time-evolution loop later in this code.
% These values are those for which Fig. 7 was obtained. 
Wmin = 0.86; 
Wmax = 0.94; 
dW = 0.01;
Wvec = Wmin : dW : Wmax;
lenW = length(Wvec);
Vmin = -0.2 + 0.0000;
Vmax = 0.2000; 
dV = 0.01;
Vvec = Vmin : dV : Vmax;
lenV = length(Vvec);


% Pauli matrices:
sig0 = [1 0; 0 1];
sig1 = [0 1; 1 0];
sig2 = 1i*[0 -1; 1 0];
sig3 = [1 0; 0 -1];


% Begin the nested loop over V (inner loop) and W (outer loop):
for iW = 1 : lenW

    % This simply informs the user what percentage of the Inner Products has been computed:
    aux_iW = round(100*iW/lenW);
    if  rem(aux_iW, 10) == 0
        disp(['  ' num2str(aux_iW) ' percent of W-values have been computed' ])
    end    

    W = Wvec(iW);                % current omega value
    beta = sqrt(1 - W^2);        % see the line below Eq. 3
    coshbz = cosh(beta*z);
    cosh2bz = 2*coshbz.^2 - 1;   % a numerically more stable way to compute cosh( 2*beta*z )
    tanhbz = tanh(beta*z);
    z_tanhbz = z .* tanhbz;    

    % Define standing soliton's components and their z-derivatives.
    % The components  [psi_1(0), psi_2(0)]^T in Eq. 3 are denoted below by  A and 1i*B: 
    A = sqrt(2) * beta * sqrt(1 + W) * coshbz./(1 + W * cosh2bz); 
    B = sqrt((1 - W)/(1 + W)) * tanhbz .* A;                      
    dzA = real( ifft( 1i*kvec .* fft(A) ) );   % dA/dz
    dzB = real( ifft( 1i*kvec .* fft(B) ) );   % dB/dz

    % The W-derivative of A and B, to be used in the W-neutral mode, Eq. 22c:
    auxfac = (cosh2bz - (2*W^2/beta)*z_tanhbz.*(cosh2bz + 1)) ./(1 + W*cosh2bz);
    dWA = ( -W/beta*(1/beta + z_tanhbz) + 1/(2*(1+W)) - auxfac ) .* A;
    dWB = ( -W/beta*(1/beta + 0) - 1/(2*(1-W)) - auxfac ) .* B - ...
          (W/(1+W))* A .*z;

    %  ---------   Set up neutral modes (NMs) ------------
    % In this W-loop, set up only the zero modes, i.e., mode_Phi0 and mode_X0, which are V-independent, 
    % and "pieces" of the associate modes, i.e., of mode_W and mode_Vel, which individually are
    % V-independent. In the V-loop below, all those "pieces" will be combined.
    % From Eqs. 50, only the first two spinor components of each mode will be required. 
    % Note:
    % For a general perturbation, one will also need to define and use the 2x2 V-dependent weight matrix 
    % for the Inner Products on the rhs's of Eqs. 50(a-d) and 51a; see Eq. 49.
    % However, for the specific perturbation considered in this code, this weight matrix is not needed
    % because it cancels out with a similar factor in the perturbation: see Eq. 69b. 
    %
    mode_Phi0(1,:) = 1i * A;
    mode_Phi0(2,:) = 1i * (1i*B);  % Eq. 22a
    
    mode_X0(1,:) = dzA;
    mode_X0(2,:) = 1i*dzB;         % Eq. 22b
    
    % mode_W = mode_W_aux1 + V*mode_W_aux2 (Eq. 22c):
    mode_W_aux1(1,:) = dWA;      %    dA/dW
    mode_W_aux1(2,:) = 1i*dWB;   % 1i*dB/dW
    % 
    mode_W_aux2(1,:) = z .* mode_Phi0(1,:);
    mode_W_aux2(2,:) = z .* mode_Phi0(2,:);
    
    % mode_Vel = mode_Vel_aux1 + V*mode_Vel_aux2 (Eq. 22d): 
    mode_Vel_aux1(1,:) = W * z .* mode_Phi0(1,:) + 0.5*(1i*B);
    mode_Vel_aux1(2,:) = W * z .* mode_Phi0(2,:) + 0.5*A;
    %
    mode_Vel_aux2(1,:) = z .* mode_X0(1,:);
    mode_Vel_aux2(2,:) = z .* mode_X0(2,:);
    
    % mode_2WPlus = mode_2WPlus_aux * exp(-2i*W*V*z)  (denoted by m_c+ in Eq. 22e):
    mode_2WPlus_aux(1,:) = 1i*B;
    mode_2WPlus_aux(2,:) = -A;
    
  
    %  ---------  Inner products between neutral modes (Eqs. 44 & 45).  -------------
    % The V-dependent factor  gamma  is omitted here; it will be restored in the V-loop. 
    NMIP_Phi0_W(iW) = 2i/(W^2 * beta);
    NMIP_X0_Vel(iW) = 2i*log( (1-beta)/W );
    NMIP_2WPlus_2WPlus(iW) = 2*beta/W;

        
    % -----------------------------------------------------------------------
    %  ---- Set up the perturbation terms -------
                   
    % The following accounts for the rhs of (69b) *without* the  (Gamma^+)^{-1}  factor.
    % (The latter factor cancels out with the weight matrix in the Inner Products; see Eq. 41.)
    %
    % The {1,1} 2x2 block in Eq. 69b (to be multiplied by (a^2 - b^2) e^{-2i phi}):
    Rpert_11(1,:) =   A; 
    Rpert_11(2,:) = 1i*B;    % sig3 * [A; iB]^* = sig0 * [A; iB] = [A; iB] 
    % The {1,2} 2x2 block in Eq. 69b (to be multiplied by  a(b^* - b)): 
    Rpert_12(1,:) = 1i*B;
    Rpert_12(2,:) = -A;      % sig3 * sig1 * ([A; iB]^*)^* = [iB; -A]; 
    % Note regarding the {1,1} 2x2 block in Eq. 69b: 
    % The factor  e^{-2i phi} = e^{-2i phitilde - 2i*W*V*z},
    % where  phi(z,t)  is defined in Eq. 13b and  
    % phitilde  is the  t-dependent, z-independent  quantity defined in Eq. 51b.
    % The  e^{-2i*W*V*z}  factor will be included in the V-loop below.
    % The  e^{-2i phitilde}  factor depends on the fast time scale and therefore in the "correct"
    % perturbation theory (see the preamble to this code), it will never appear (since its
    % average value is zero).  If one wishes to implement the "wrong" perturbation theory
    % (again, see the preamble), that factor is to be included in the time-evolution loop later. 
    

    % -----------------------------------------------------------------------------------
    % The loop over Vel-values:
    for  iV = 1 : lenV
        V = Vvec(iV);
        gam = 1/sqrt(1-V^2);

        % The following is needed to compute inner products of Eq. 69b with mode_c+; see Eq. 22e:
        exp2iWVz = exp(2i*W*V*z);
        mode_2WPlus(1,:) = mode_2WPlus_aux(1,:) ./ exp2iWVz;
        mode_2WPlus(2,:) = mode_2WPlus_aux(2,:) ./ exp2iWVz;
                                       
        
        %  -------- Inner products of NMs with (this specific) perturbation  ---------  
        % Note 1:
        % Split g(x) into the (z-dependent, Xcent-independent) and  (z-independent, Xcent-dependent) parts:
        % sin(q1*z/gam + q0 + q1*Xcent) = sin(q0*z/gam+q0)*cos(q1*Xcent) + cos(q0*z/gam+q0)*sin(q1*Xcent);
        % see Eq. 63.
        % The (z-dependent, Xcent-independent) parts are computed below; 
        % the (z-independent, Xcent-dependent) ones,  in the time evolution loop later. 
        for  icomp = 1 : 2
            Rpert_11_sin(icomp,:) = Rpert_11(icomp,:) .* (epspert * sin(q1*z/gam +q0));
            Rpert_11_cos(icomp,:) = Rpert_11(icomp,:) .* (epspert * cos(q1*z/gam +q0));
            Rpert_12_sin(icomp,:) = Rpert_12(icomp,:) .* (epspert * sin(q1*z/gam +q0));
            Rpert_12_cos(icomp,:) = Rpert_12(icomp,:) .* (epspert * cos(q1*z/gam +q0));
        end

        % Note 2:
        % Recall from Eqs. 41 (or 49) and 69b that the Inner Products will not involve the
        % weight  Gamma^+  *for this specific perturbation*. 
        
        % Inner Products with the Phi0-mode:
        IP_Rpert_11_sin_Phi0 = trapz( sum( conj(mode_Phi0 .* exp2iWVz) .* Rpert_11_sin ) ) * dz;
        IP_Rpert_11_cos_Phi0 = trapz( sum( conj(mode_Phi0 .* exp2iWVz) .* Rpert_11_cos ) ) * dz;
        % Note: The  conj(exp2iWVz)  comes from  exp(-2i*W*V*z) which multiplies  Rpert_11,
        %       not from the NM.
        IP_Rpert_12_sin_Phi0 = trapz( sum( conj(mode_Phi0) .* Rpert_12_sin ) ) * dz;
        IP_Rpert_12_cos_Phi0 = trapz( sum( conj(mode_Phi0) .* Rpert_12_cos ) ) * dz;

        % Inner Products with the X0-mode:
        IP_Rpert_11_sin_X0 = trapz( sum( conj(mode_X0 .* exp2iWVz) .* Rpert_11_sin ) ) * dz;
        IP_Rpert_11_cos_X0 = trapz( sum( conj(mode_X0 .* exp2iWVz) .* Rpert_11_cos ) ) * dz;
        IP_Rpert_12_sin_X0 = trapz( sum( conj(mode_X0) .* Rpert_12_sin ) ) * dz;
        IP_Rpert_12_cos_X0 = trapz( sum( conj(mode_X0) .* Rpert_12_cos ) ) * dz;

        % Inner Products with the W-mode:
        IP_Rpert_11_sin_W = trapz( sum( conj( (mode_W_aux1 + V*mode_W_aux2) .* exp2iWVz) .* ...
                                        Rpert_11_sin ) ) * dz;
        IP_Rpert_11_cos_W = trapz( sum( conj( (mode_W_aux1 + V*mode_W_aux2) .* exp2iWVz) .* ...
                                        Rpert_11_cos ) ) * dz;
        IP_Rpert_12_sin_W = trapz( sum( conj(mode_W_aux1 + V*mode_W_aux2) .* Rpert_12_sin ) ) * dz;
        IP_Rpert_12_cos_W = trapz( sum( conj(mode_W_aux1 + V*mode_W_aux2) .* Rpert_12_cos ) ) * dz;

        % Inner Products with the Vel-mode:
        IP_Rpert_11_sin_Vel = trapz( sum( conj( (mode_Vel_aux1 + V*mode_Vel_aux2) .* exp2iWVz) .* ...
                                          Rpert_11_sin ) ) * dz;
        IP_Rpert_11_cos_Vel = trapz( sum( conj( (mode_Vel_aux1 + V*mode_Vel_aux2) .* exp2iWVz) .* ...
                                          Rpert_11_cos ) ) * dz;
        IP_Rpert_12_sin_Vel = trapz( sum( conj(mode_Vel_aux1 + V*mode_Vel_aux2) .* Rpert_12_sin ) ) * dz;
        IP_Rpert_12_cos_Vel = trapz( sum( conj(mode_Vel_aux1 + V*mode_Vel_aux2) .* Rpert_12_cos ) ) * dz;

        % Inner Products with the (c+)-mode:
        IP_Rpert_11_sin_2WPlus = trapz( sum( conj(mode_2WPlus .* exp2iWVz) .* Rpert_11_sin ) ) * dz;
        IP_Rpert_11_cos_2WPlus = trapz( sum( conj(mode_2WPlus .* exp2iWVz) .* Rpert_11_cos ) ) * dz;
        IP_Rpert_12_sin_2WPlus = trapz( sum( conj(mode_2WPlus) .* Rpert_12_sin ) ) * dz;
        IP_Rpert_12_cos_2WPlus = trapz( sum( conj(mode_2WPlus) .* Rpert_12_cos ) ) * dz;



        % -------- Quantities denoted as  h_{alpha, sin/cos}  in Eq. 63, except that 
        %          they will not be multiplied by the (a,b,t)-dependent factors here;
        %          this will be done later in the time-evolution loop.  
        %          Due to this distinction, we will denote these quantities  by F rather than  h. 
        %          Note 1:
        %          The denominators of the expressions corresponding to Eqs. 50(a-d)
        %          are real-valued. This is why they can be moved to the rhs's of 50(a-d)
        %          before taking  Re. The  Re  will be taken after we perform multiplications
        %          of the  F_1j's  with the  (a,b)-dependent factors. 
        %          The rhs of the expression corresponding to Eq. 51a is meant to be complex-valued.
        %          Note 2: 
        %          Since the gamma-factor was omitted in the Inner Products between NMs (listed
        %          before the beginning of the V-loop), this factor is restored below. 
        % -------- 

        % alpha = W; see Eq. 50a:
        F_11_W_sin(iW, iV) = IP_Rpert_11_sin_Phi0 / (1i* gam * NMIP_Phi0_W(iW));
        F_11_W_cos(iW, iV) = IP_Rpert_11_cos_Phi0 / (1i* gam * NMIP_Phi0_W(iW));
        F_12_W_sin(iW, iV) = IP_Rpert_12_sin_Phi0 / (1i* gam * NMIP_Phi0_W(iW));
        F_12_W_cos(iW, iV) = IP_Rpert_12_cos_Phi0 / (1i* gam * NMIP_Phi0_W(iW));

        % alpha = Vel; see Eq. 50b:
        F_11_Vel_sin(iW, iV) = IP_Rpert_11_sin_X0 / (1i* gam^3 * NMIP_X0_Vel(iW));
        F_11_Vel_cos(iW, iV) = IP_Rpert_11_cos_X0 / (1i* gam^3 * NMIP_X0_Vel(iW));
        F_12_Vel_sin(iW, iV) = IP_Rpert_12_sin_X0 / (1i* gam^3 * NMIP_X0_Vel(iW));
        F_12_Vel_cos(iW, iV) = IP_Rpert_12_cos_X0 / (1i* gam^3 * NMIP_X0_Vel(iW));

        % alpha = Phi0; see Eq. 50c (this is only its rhs):
        F_11_Phi0_sin(iW, iV) = IP_Rpert_11_sin_W / (-1i* gam * NMIP_Phi0_W(iW));
        F_11_Phi0_cos(iW, iV) = IP_Rpert_11_cos_W / (-1i* gam * NMIP_Phi0_W(iW));
        F_12_Phi0_sin(iW, iV) = IP_Rpert_12_sin_W / (-1i* gam * NMIP_Phi0_W(iW));
        F_12_Phi0_cos(iW, iV) = IP_Rpert_12_cos_W / (-1i* gam * NMIP_Phi0_W(iW));

        % alpha = X0; see Eq. 50d:
        F_11_X0_sin(iW, iV) = IP_Rpert_11_sin_Vel / (1i* gam^2 * NMIP_X0_Vel(iW));
        F_11_X0_cos(iW, iV) = IP_Rpert_11_cos_Vel / (1i* gam^2 * NMIP_X0_Vel(iW));
        F_12_X0_sin(iW, iV) = IP_Rpert_12_sin_Vel / (1i* gam^2 * NMIP_X0_Vel(iW));
        F_12_X0_cos(iW, iV) = IP_Rpert_12_cos_Vel / (1i* gam^2 * NMIP_X0_Vel(iW));

        % alpha = p; see Eq. 51a:
        F_11_p2W_sin(iW, iV) = IP_Rpert_11_sin_2WPlus / (-1i* gam * NMIP_2WPlus_2WPlus(iW));
        F_11_p2W_cos(iW, iV) = IP_Rpert_11_cos_2WPlus / (-1i* gam * NMIP_2WPlus_2WPlus(iW));
        F_12_p2W_sin(iW, iV) = IP_Rpert_12_sin_2WPlus / (-1i* gam * NMIP_2WPlus_2WPlus(iW));
        F_12_p2W_cos(iW, iV) = IP_Rpert_12_cos_2WPlus / (-1i* gam * NMIP_2WPlus_2WPlus(iW));
        
    end  % end of loop over  V
    
end  % end of loop over  W



% --------------------------------------------------------------------------
% --------------------------------------------------------------------------
% Solve the evolution equations 50(a-d) and 51  by the modified Euler method:
%  y' = f(y,t)  =>
%  ybar = y_n + dt * f(t_n, y_n),
%  y_{n+1} = 0.5*( y_n + ybar + dt * f(t_{n+1}, ybar) )

dt = 0.01/5;             % time step
tmax = 1500;             % max evolution time
tvec = 0 : dt : tmax;
nmax = round(tmax/dt);   % number of time steps in the calculation

% Initial conditions:
W_ini = 0.9; 
Vel_ini = 0.01;
Xcent_ini = 0;
Phi0_ini = 0;
p2W_ini = 1i*1e-6;        % p must be moved slightly away from zero because in the equation for
                          % Phi0 (see below) one has the factor  |q|^2/q . 

% Evolution variables are denoted by ev...:                           
evW(1) = W_ini;
evVel(1) = Vel_ini;
evX0(1) = 0;              % This is the soliton's "free parameter" X0 (not Xcent!) 
evXcent(1) = Xcent_ini;   % dXcent/dt = dX0/dt + Vel; see Eq. 57.
evPhi0(1) = Phi0_ini;
evPhase_aux(1) = 0;       % In Eq. 51b, Phitilde =  - Phase_aux + Phase_mod, 
                          % where  
                          % dPhase_aux/dt = W/gamma,  and
                          % Phase_mod = Phi0 + gam*V*W*X0 (not Xcent!).
evp2W(1) = p2W_ini;

%
% Compute the soliton's charge  \int (|psi_1|^2 + |psi_2|^2) dx  at the initial time:
%
gamma = 1/sqrt( 1 - evVel(1)^2 );   
expfac = exp( -2i*( evW(1)*evVel(1)* (z + gamma*evX0(1)) - evPhase_aux(1) + evPhi0(1) ) );
         % The above is exp(-2i phi(z,t)); Eq. 13b
b2W = evp2W(1) / sqrt(1 - abs(evp2W(1))^2);  % b, Eq. 52
a2W = sqrt( 1 + abs(b2W)^2 );                % a, Eq. 6
%
W = evW(1);                  
beta = sqrt(1 - W^2);
coshbz = cosh(beta*z);
cosh2bz = 2*coshbz.^2 - 1;   % cosh( 2*beta*z )
tanhbz = tanh(beta*z);
z_tanhbz = z .* tanhbz;
%
% Define standing soliton's components \psi_{1,2(0)} as at the beginning of W-loop:
A = sqrt(2) * beta * sqrt(1 + W) * coshbz./(1 + W * cosh2bz); 
B = sqrt((1 - W)/(1 + W)) * tanhbz .* A;         
% 
% Below we compute components of the initial soliton as per Eq. 5.
% Note 1:
% Here, we use  e^{ 1i phi(z,t) },  which generalizes  e^{-1i \omega t}  in Eq. 5.
% (We have multiplied the expressions inside  abs(...)  below by  e^{ -1i phi(z,t) },
%  which does not change the result.)
% Note 2:
% We use expressions for the soliton with  Vel=0. Strictly speaking, one should
% first obtain expressions of the soliton moving with  Vel = evVel(1).
% However, in the case of the parametric perturbation given by Eq. 68b,
% the velocity of the soliton is affected very little, and if evVel(1) << 1,
% then one can consider the soliton to be standing.
% (In this regard, considering  gamma  to be distinct from  1  is redundant.
%  Along these lines, we disregard  gamma  in  dx = dz/gamma .)
%
comp1sq = abs( a2W * A +    b2W*(-1i*B).*expfac ).^2;
comp2sq = abs( a2W * 1i*B + b2W*(    A).*expfac ).^2;
SolitonCharge(1) = trapz( comp1sq + comp2sq ) *dz;
counter_charge = 1;


%    --------      Time-evolution loop:     ---------------
%
for  i = 1 : nmax

    % Compute the indices of the closest lowest W and V on the grid and 
    % the relative (w.r.t dW and dV) deviations tau{W,V} 
    % of the current (W,V)-point from that lowest grid point. 
    % In Eqs. 61, "tau" is denoted by "u". 
    iWlow = floor( (evW(i)-Wmin)/dW ) + 1;
    iWupp = min(iWlow+1, lenW);  % We expect iWlow < lenW always, but just in case allow for the
                                 % case iWlow - lenW;  and same for  iVlow & lenV  below. 
    tauW = (evW(i) - Wvec(iWlow))/dW; 
    iVellow = floor( (evVel(i)-Vmin)/dV ) + 1;
    iVelupp = min(iVellow+1, lenV);
    tauVel = (evVel(i) - Vvec(iVellow))/dV; 
    
    % Approximate the F-terms at the current (W,V)-point by a linear interpolation from the grid;
    % see Eq. 61a. The "cur" in the names stands for "current".
    cur_F_11_W_sin = F_11_W_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                     F_11_W_sin(iWupp,iVellow)*tauW + F_11_W_sin(iWlow,iVelupp)*tauVel;
    cur_F_11_W_cos = F_11_W_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                     F_11_W_cos(iWupp,iVellow)*tauW + F_11_W_cos(iWlow,iVelupp)*tauVel;
    cur_F_12_W_sin = F_12_W_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                     F_12_W_sin(iWupp,iVellow)*tauW + F_12_W_sin(iWlow,iVelupp)*tauVel;
    cur_F_12_W_cos = F_12_W_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                     F_12_W_cos(iWupp,iVellow)*tauW + F_12_W_cos(iWlow,iVelupp)*tauVel;
    %
    cur_F_11_Vel_sin = F_11_Vel_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_11_Vel_sin(iWupp,iVellow)*tauW + F_11_Vel_sin(iWlow,iVelupp)*tauVel;
    cur_F_11_Vel_cos = F_11_Vel_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_11_Vel_cos(iWupp,iVellow)*tauW + F_11_Vel_cos(iWlow,iVelupp)*tauVel;
    cur_F_12_Vel_sin = F_12_Vel_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_12_Vel_sin(iWupp,iVellow)*tauW + F_12_Vel_sin(iWlow,iVelupp)*tauVel;
    cur_F_12_Vel_cos = F_12_Vel_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_12_Vel_cos(iWupp,iVellow)*tauW + F_12_Vel_cos(iWlow,iVelupp)*tauVel;
    % 
    cur_F_11_X0_sin = F_11_X0_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                      F_11_X0_sin(iWupp,iVellow)*tauW + F_11_X0_sin(iWlow,iVelupp)*tauVel;
    cur_F_11_X0_cos = F_11_X0_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                      F_11_X0_cos(iWupp,iVellow)*tauW + F_11_X0_cos(iWlow,iVelupp)*tauVel;
    cur_F_12_X0_sin = F_12_X0_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                      F_12_X0_sin(iWupp,iVellow)*tauW + F_12_X0_sin(iWlow,iVelupp)*tauVel;
    cur_F_12_X0_cos = F_12_X0_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                      F_12_X0_cos(iWupp,iVellow)*tauW + F_12_X0_cos(iWlow,iVelupp)*tauVel;
    %
    cur_F_11_Phi0_sin = F_11_Phi0_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                        F_11_Phi0_sin(iWupp,iVellow)*tauW + F_11_Phi0_sin(iWlow,iVelupp)*tauVel;
    cur_F_11_Phi0_cos = F_11_Phi0_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                        F_11_Phi0_cos(iWupp,iVellow)*tauW + F_11_Phi0_cos(iWlow,iVelupp)*tauVel;
    cur_F_12_Phi0_sin = F_12_Phi0_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                        F_12_Phi0_sin(iWupp,iVellow)*tauW + F_12_Phi0_sin(iWlow,iVelupp)*tauVel;
    cur_F_12_Phi0_cos = F_12_Phi0_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                        F_12_Phi0_cos(iWupp,iVellow)*tauW + F_12_Phi0_cos(iWlow,iVelupp)*tauVel;
    %
    cur_F_11_p2W_sin = F_11_p2W_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_11_p2W_sin(iWupp,iVellow)*tauW + F_11_p2W_sin(iWlow,iVelupp)*tauVel;
    cur_F_11_p2W_cos = F_11_p2W_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_11_p2W_cos(iWupp,iVellow)*tauW + F_11_p2W_cos(iWlow,iVelupp)*tauVel;
    cur_F_12_p2W_sin = F_12_p2W_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_12_p2W_sin(iWupp,iVellow)*tauW + F_12_p2W_sin(iWlow,iVelupp)*tauVel;
    cur_F_12_p2W_cos = F_12_p2W_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_12_p2W_cos(iWupp,iVellow)*tauW + F_12_p2W_cos(iWlow,iVelupp)*tauVel;
                   
                          
    %   ---  Compute intermediate values of the variables in the modified Euler method:  ---
    %                    ybar = y_n + dt * f(t_n, y_n)

    cur_t = (i-1)*dt;                         % t_n
    cur_gam = 1/sqrt( 1 - evVel(i)^2 );       % gamma(t_n) 
    cur_sinq1Xcent = sin(q1 * evXcent(i));    % see Eq. 63
    cur_cosq1Xcent = cos(q1 * evXcent(i));
    cur_p2W_aux_factor = (1 - abs(evp2W(i))^2);                 % 1/a^2 = sech^2 c  (Eqs. 52 and 20)
    cur_p2W_11_factor = (1 - evp2W(i)^2) / cur_p2W_aux_factor;  % ( a^2 - b^2 )
    cur_p2W_12_factor = (conj(evp2W(i)) - evp2W(i)) / cur_p2W_aux_factor;
                                                                % a * ( b^* - b )  (Eq. 52)

    %
    barPhase_aux = evPhase_aux(i) + dt * evW(i)/cur_gam;
    %
    % Note:
    % The rhs's of Eqs. 50(a-d) do NOT have the t-dependent factor e^{2i phitilde},
    % which the rhs of Eq. 51a has. Therefore, the contribution of the {1,1} 2x2 block
    % of the rhs of Eq. 69b, i.e., terms with cur_F_11_..., to the evolutions 
    % of  {W,Vel,Phi0,X0}  will be zero.
    %
    % For Eq. 50a using Eq. 63:
    cur_fullrhs_W = 2*real( (cur_F_12_W_sin * cur_cosq1Xcent + cur_F_12_W_cos * cur_sinq1Xcent) ...
                            * cur_p2W_12_factor );
    barW = evW(i) + dt * cur_fullrhs_W;
    %
    % For Eq. 50b using Eq. 63:
    cur_fullrhs_Vel = 2*real( (cur_F_12_Vel_sin * cur_cosq1Xcent + cur_F_12_Vel_cos * cur_sinq1Xcent) ...
                              * cur_p2W_12_factor );
    barVel = evVel(i) + dt * cur_fullrhs_Vel;
    %
    % For Eq. 50d (50c will be handled last, after handling Eq. 51a) using Eq. 63:
    cur_fullrhs_X0 = 2*real( (cur_F_12_X0_sin * cur_cosq1Xcent + cur_F_12_X0_cos * cur_sinq1Xcent) ...
                             * cur_p2W_12_factor );
    barX0 = evX0(i) + dt * cur_fullrhs_X0;
    %
    % Eq. 57:
    barXcent = evXcent(i) + dt * (cur_fullrhs_X0 + evVel(i));
    %
    % Note:
    % The rhs of Eq. 51a DOES have the t-dependent factor e^{2i phitilde},
    % Therefore, the contribution of the {1,1} 2x2 block on the rhs of Eq. 69b
    % will be NONzero (see also Eq. 70).  
    % On the contrary, the {1,2} block, i.e., terms with cur_F_12_..., will NOT
    % contribute to the evolution of  p2W. 
    %
    % For Eq. 51a using Eq. 63:
    cur_fullrhs_p2W = cur_p2W_aux_factor * ...  % 1 - |p|^2  from Eq. 51a
                      cur_p2W_11_factor * ...   % (a^2 - b^2)  from Eq. 69b
                      (cur_F_11_p2W_sin * cur_cosq1Xcent + cur_F_11_p2W_cos * cur_sinq1Xcent);
    barp2W = evp2W(i) + dt * cur_fullrhs_p2W;
    %
    % For Eq. 50c using Eq. 63:
    cur_fullrhs_Phi0 = 2*real( (cur_F_12_Phi0_sin * cur_cosq1Xcent + cur_F_12_Phi0_cos * cur_sinq1Xcent) ...
                               * cur_p2W_12_factor );
    % The following includes the contributions of the 2nd and 3rd terms 
    % on the lhs of Eq. 50c to the expression for  \dot{Phi0}:
    cur_fullrhs_MOD_Phi0 = cur_fullrhs_Phi0 - cur_gam * evX0(i) * ...
                           (cur_fullrhs_W * evVel(i) + cur_gam^2 * cur_fullrhs_Vel * evW(i)) - ... 
                            ... % the above term is due to  γ x0( ˙ω v + γ^2 ω ˙v)
                           imag( cur_fullrhs_p2W / cur_p2W_aux_factor * ( abs(evp2W(i))^2/evp2W(i) ) );  
                                % the above term is due to  \dot{∆ϕ} sinh^2(c),  which can be rewritten as
                                % Im [ \dot{ log(p) } ] * |p|^2 / (1 - |p|^2), 
                                % where one recalls that  dot{ log(p) } = \dot{p}/p.
    barPhi0 = evPhi0(i) + dt * cur_fullrhs_MOD_Phi0;
    

    % --- Compute the updated values of the variables in the modified Euler method:  --- 
    %          y_{n+1} = 0.5 * ( y_n + ybar + f(t_{n+1}, ybar) )
    %
    % Compute the indices of the closest lowest W and V on the grid and 
    % the relative (w.r.t dW and dV) deviations tau{W,V} 
    % of the intermediate (W,V)-point from that lowest grid point. 
    % This is the same as in the predictor step of the modified Euler method.
    iWlow = floor( (barW-Wmin)/dW ) + 1;
    iWupp = min(iWlow+1, lenW);  % We expect iWlow < lenW always, but just in case allow for the
                                 % case iWlow - lenW;  and same for  iVlow & lenV  below. 
    tauW = (barW - Wvec(iWlow))/dW; 
    iVellow = floor( (barVel-Vmin)/dV ) + 1;
    iVelupp = min(iVellow+1, lenV);
    tauVel = (barVel - Vvec(iVellow))/dV; 

    % Approximate the F-terms at the intermediate (W,V)-point by a linear interpolation;
    % this is the same as in the predictor step of the modified Euler above, and the names
    % with "cur_" can be reused.
    cur_F_11_W_sin = F_11_W_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                     F_11_W_sin(iWupp,iVellow)*tauW + F_11_W_sin(iWlow,iVelupp)*tauVel;
    cur_F_11_W_cos = F_11_W_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                     F_11_W_cos(iWupp,iVellow)*tauW + F_11_W_cos(iWlow,iVelupp)*tauVel;
    cur_F_12_W_sin = F_12_W_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                     F_12_W_sin(iWupp,iVellow)*tauW + F_12_W_sin(iWlow,iVelupp)*tauVel;
    cur_F_12_W_cos = F_12_W_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                     F_12_W_cos(iWupp,iVellow)*tauW + F_12_W_cos(iWlow,iVelupp)*tauVel;
    %
    cur_F_11_Vel_sin = F_11_Vel_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_11_Vel_sin(iWupp,iVellow)*tauW + F_11_Vel_sin(iWlow,iVelupp)*tauVel;
    cur_F_11_Vel_cos = F_11_Vel_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_11_Vel_cos(iWupp,iVellow)*tauW + F_11_Vel_cos(iWlow,iVelupp)*tauVel;
    cur_F_12_Vel_sin = F_12_Vel_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_12_Vel_sin(iWupp,iVellow)*tauW + F_12_Vel_sin(iWlow,iVelupp)*tauVel;
    cur_F_12_Vel_cos = F_12_Vel_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_12_Vel_cos(iWupp,iVellow)*tauW + F_12_Vel_cos(iWlow,iVelupp)*tauVel;
    % 
    cur_F_11_X0_sin = F_11_X0_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                      F_11_X0_sin(iWupp,iVellow)*tauW + F_11_X0_sin(iWlow,iVelupp)*tauVel;
    cur_F_11_X0_cos = F_11_X0_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                      F_11_X0_cos(iWupp,iVellow)*tauW + F_11_X0_cos(iWlow,iVelupp)*tauVel;
    cur_F_12_X0_sin = F_12_X0_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                      F_12_X0_sin(iWupp,iVellow)*tauW + F_12_X0_sin(iWlow,iVelupp)*tauVel;
    cur_F_12_X0_cos = F_12_X0_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                      F_12_X0_cos(iWupp,iVellow)*tauW + F_12_X0_cos(iWlow,iVelupp)*tauVel;
    %
    cur_F_11_Phi0_sin = F_11_Phi0_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                        F_11_Phi0_sin(iWupp,iVellow)*tauW + F_11_Phi0_sin(iWlow,iVelupp)*tauVel;
    cur_F_11_Phi0_cos = F_11_Phi0_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                        F_11_Phi0_cos(iWupp,iVellow)*tauW + F_11_Phi0_cos(iWlow,iVelupp)*tauVel;
    cur_F_12_Phi0_sin = F_12_Phi0_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                        F_12_Phi0_sin(iWupp,iVellow)*tauW + F_12_Phi0_sin(iWlow,iVelupp)*tauVel;
    cur_F_12_Phi0_cos = F_12_Phi0_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                        F_12_Phi0_cos(iWupp,iVellow)*tauW + F_12_Phi0_cos(iWlow,iVelupp)*tauVel;
    %
    cur_F_11_p2W_sin = F_11_p2W_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_11_p2W_sin(iWupp,iVellow)*tauW + F_11_p2W_sin(iWlow,iVelupp)*tauVel;
    cur_F_11_p2W_cos = F_11_p2W_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_11_p2W_cos(iWupp,iVellow)*tauW + F_11_p2W_cos(iWlow,iVelupp)*tauVel;
    cur_F_12_p2W_sin = F_12_p2W_sin(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_12_p2W_sin(iWupp,iVellow)*tauW + F_12_p2W_sin(iWlow,iVelupp)*tauVel;
    cur_F_12_p2W_cos = F_12_p2W_cos(iWlow,iVellow)*(1 - tauW - tauVel) + ...
                       F_12_p2W_cos(iWupp,iVellow)*tauW + F_12_p2W_cos(iWlow,iVelupp)*tauVel;


    % Update the solution at the next time step:  y_{n+1} = 0.5 * ( y_n + ybar + dt * f(t_{n+1}, ybar) ).
    % Recall that "cur_" in the names of the rhs's is reused from the predictor step,
    % but those quantities have been updated in that step.
    % Also, the entire process below follows that in the predictor step, just with the quantities
    % updated in that step. See more detailed notes there. 
    %
    cur_gam = 1/sqrt( 1 - barVel^2 );
    cur_sinq1Xcent = sin(q1 * barXcent);
    cur_cosq1Xcent = cos(q1 * barXcent);
    cur_p2W_aux_factor = (1 - abs(barp2W)^2);                           % 1 - |bar{p}|^2
    cur_p2W_11_factor = (1 - barp2W^2) / cur_p2W_aux_factor;            % (bar{a}^2 - bar{b}^2) 
    cur_p2W_12_factor = (conj(barp2W) - barp2W) / cur_p2W_aux_factor;   % bar{a} * (bar{b}^* - bar{b})

    %
    evPhase_aux(i+1) = 0.5*( evPhase_aux(i) + barPhase_aux + dt * barW/cur_gam );
    %
    % For Eq. 50a using Eq. 63:
    bar_fullrhs_W = 2*real( (cur_F_12_W_sin * cur_cosq1Xcent + cur_F_12_W_cos * cur_sinq1Xcent) ...
                            * cur_p2W_12_factor );
    evW(i+1) = 0.5*( evW(i) + barW + dt * bar_fullrhs_W );
    %
    % For Eq. 50b using Eq. 63:
    bar_fullrhs_Vel = 2*real( (cur_F_12_Vel_sin * cur_cosq1Xcent + cur_F_12_Vel_cos * cur_sinq1Xcent) ...
                              * cur_p2W_12_factor );
    evVel(i+1) = 0.5*( evVel(i) + barVel + dt * bar_fullrhs_Vel );
    %
    % For Eq. 50d using Eq. 63:
    bar_fullrhs_X0 = 2*real( (cur_F_12_X0_sin * cur_cosq1Xcent + cur_F_12_X0_cos * cur_sinq1Xcent) ...
                             * cur_p2W_12_factor );
    evX0(i+1) = 0.5*( evX0(i) + barX0 + dt * bar_fullrhs_X0 );
    %
    % For Eq. 57:
    evXcent(i+1) = 0.5*( evXcent(i) + barXcent + dt * (bar_fullrhs_X0 + barVel) );
    %
    % Eq. 51a using Eq. 63:
    bar_fullrhs_p2W = cur_p2W_aux_factor * ...
                      cur_p2W_11_factor * ...
                      (cur_F_11_p2W_sin * cur_cosq1Xcent + cur_F_11_p2W_cos * cur_sinq1Xcent);
    evp2W(i+1) = 0.5*( evp2W(i) + barp2W + dt * bar_fullrhs_p2W );
    % 
    % For Eq. 50c using Eq. 63:
    bar_fullrhs_Phi0 = 2*real( (cur_F_12_Phi0_sin * cur_cosq1Xcent + cur_F_12_Phi0_cos * cur_sinq1Xcent) ...
                               * cur_p2W_12_factor );
    % The following includes the contributions of the 2nd and 3rd terms 
    % on the lhs of Eq. 50c to the expression for  \dot{Phi0}:
    bar_fullrhs_MOD_Phi0 = bar_fullrhs_Phi0 - cur_gam * barX0 * ...
                           (bar_fullrhs_W * barVel + cur_gam^2 * bar_fullrhs_Vel * barW) - ... 
                            ... % the above term is due to  γ x0( ˙ω v + γ^2 ω ˙v)
                           imag( bar_fullrhs_p2W / cur_p2W_aux_factor * ( abs(barp2W)^2/barp2W ) );
                                % the above term is due to  \dot{∆ϕ} sinh^2(c)
    evPhi0(i+1) = 0.5*( evPhi0(i) + barPhi0 + dt * bar_fullrhs_MOD_Phi0 );
    %           
                     

    % Compute soliton's charge every  skipstep  (defined below) time steps.
    % This is the same as at the initial step (i=1), except that at each  i
    % one uses the current  evW . See comments made there. 
    skipstep = 50;
    if  rem(i+1, skipstep) == 0
        counter_charge = counter_charge + 1;
        %
        gamma = 1/sqrt( 1 - evVel(i+1)^2 );   
        expfac = exp( -2i*( evW(i+1)*evVel(i+1)* (z + gamma*evX0(i+1)) - evPhase_aux(i+1) + evPhi0(i+1) ) );
                 % The above is exp(-2i phi(z,t)); Eq. 13b
        b2W = evp2W(i+1) / sqrt(1 - abs(evp2W(i+1))^2);
        a2W = sqrt( 1 + abs(b2W)^2 );
        %
        W = evW(i+1);          % current omega value
        beta = sqrt(1 - W^2);  % see the line below Eq. 3
        coshbz = cosh(beta*z);
        cosh2bz = 2*coshbz.^2 - 1;   % a numerically more stable way to compute cosh( 2*beta*z )
        tanhbz = tanh(beta*z);
        z_tanhbz = z .* tanhbz;
        %
        % Define standing soliton's components \psi_{1,2(0)}
        A = sqrt(2) * beta * sqrt(1 + W) * coshbz./(1 + W * cosh2bz); 
        B = sqrt((1 - W)/(1 + W)) * tanhbz .* A;                      
        % 
        % Components of the bi-frequency soliton using Eq. 5:
        comp1sq = abs( a2W * A +    b2W*(-1i*B).*expfac ).^2;
        comp2sq = abs( a2W * 1i*B + b2W*(    A).*expfac ).^2;
        SolitonCharge(counter_charge) = trapz( comp1sq + comp2sq ) *dz;

    end    % end of loop checking if one is to compute the soliton's charge


end        % end of the time-evolution loop 



% ---------------------------------------------------------------------------
%
% Plot the evolution of the soliton parameters
figure(291);
subplot(221);
plot(tvec, evW)
ylabel('Omega')
subplot(222);
plot(tvec, evVel)
ylabel('Velocity')
subplot(223);
plot(tvec, evXcent)
ylabel('X-center')
subplot(224);
plot(tvec, real( evp2W./sqrt(1-abs(evp2W).^2) ),'g:', ...
     tvec, imag( evp2W./sqrt(1-abs(evp2W).^2) ),'k:', 'linewidth', 2) 
ylabel('Re,Im(b)')
legend('Re','Im') 

figure(292);
subplot(221);
plot(tvec, evX0)
ylabel('X0')
subplot(222);
plot(tvec, evPhi0)
ylabel('\phi_0')
subplot(223);
plot(tvec, evPhase_aux)
ylabel('\int \omega/\gamma  dt')
subplot(224);
plot(tvec(1:skipstep:end), SolitonCharge)
ylabel('Soliton`s Charge')








