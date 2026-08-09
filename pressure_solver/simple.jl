module simple

    using SparseArrays, LinearAlgebra, IterativeSolvers
    export simple_step, ib_setup

    function build_blocks(ops, Iu, Ru, Iv, Rv)
        NL = size(Iu, 1)
        L  = -ops.L_p
        Bt = [ops.DIV_X*Ru   ops.DIV_Y*Rv]             
        B  = [-(Iu*ops.DIV_X');                       
            -(Iv*ops.DIV_Y')]
        C  = sparse(-0.5I, 2NL, 2NL)             
        return L, B, Bt, C
    end

    function make_poisson_solver(L::SparseMatrixCSC; pin::Int=1)
        Lp = copy(L)
        Lp[pin, :] .= 0.0
        Lp[pin, pin] = 1.0
        F = lu(Lp)

        return function (b::AbstractVector)
            c = copy(b)
            c .-= sum(c) / length(c)    
            c[pin] = 0.0
            return F \ c
        end
    end

    function build_schur(B, Bt, C, psolve; thresh::Float64=1e-4)
        n = size(Bt, 2)                                  
        S = zeros(size(B, 1), n)
        Threads.@threads for j in 1:n
            z       = psolve(Vector(Bt[:, j]))        
            S[:, j] = B * z                             
        end
        S .-= Matrix(C)                               

        if thresh > 0
            S[abs.(S) .< thresh] .= 0.0
            return sparse(S)
        end
        return S
    end

    struct IBSchur
        L; B; Bt; C
        S
        psolve
        NL::Int
        Nc::Int
    end

    function ib_setup(ops, Iu, Ru, Iv, Rv; thresh=1e-3, pin=1)
        L, B, Bt, C = build_blocks(ops, Iu, Ru, Iv, Rv)
        psolve = make_poisson_solver(L; pin=pin)          # factor L once
        S      = build_schur(B, Bt, C, psolve; thresh=thresh)
        return IBSchur(L, B, Bt, C, S, psolve, size(Iu,1), size(L,1))
    end


    function schur_step(ib::IBSchur, rhs_p, rhs_F; tol=1e-9)
        y   = ib.psolve(rhs_p)                        
        rhs = ib.B * y .- rhs_F
        Fp  = bicgstabl(ib.S, rhs; reltol=tol, log=true)[1]
        pp = ib.psolve(rhs_p .- ib.Bt * Fp)              
        return pp, Fp
    end


    function simple_step(ib::IBSchur, ops, Iu, Ru, Iv, Rv, u_star, v_star, dt;
                            u_body=nothing, v_body=nothing)
        NL = ib.NL
        Ub = u_body === nothing ? zeros(NL) : u_body
        Vb = v_body === nothing ? zeros(NL) : v_body

        u_shape = size(u_star)
        v_shape = size(v_star)

        u_star = u_star[:]
        v_star = v_star[:]

        rhs_p = -(3/(2dt)) .* (ops.DIV_X*u_star .+ ops.DIV_Y*v_star .+ ops.DIV_X_bc*u_star)
        rhs_F =  (3/(2dt)) .* vcat(Iu*u_star .- Ub, Iv*v_star .- Vb)

        pp, Fp = schur_step(ib, rhs_p, rhs_F)
        Fx, Fy = Fp[1:NL], Fp[NL+1:end]

        # --- velocity correction
        up = -(2/3)*dt .* (-(ops.DIV_X'*pp) .- Ru*Fx)
        vp = -(2/3)*dt .* (-(ops.DIV_Y'*pp) .- Rv*Fy)
        un = u_star .+ up
        vn = v_star .+ vp

        un = reshape(un, u_shape)
        vn = reshape(vn, v_shape)

        return un, vn, pp, Fx, Fy
    end

end
