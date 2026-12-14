; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_proj_q_a_0_aiv_0(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 528
  br label %3

3:                                                ; preds = %aivscope.latch, %1
  %4 = phi i64 [ %25, %aivscope.latch ], [ 0, %1 ]
  %5 = icmp slt i64 %4, 1
  br i1 %5, label %6, label %26

6:                                                ; preds = %3
  %7 = getelementptr bfloat, ptr addrspace(6) %0, i64 0
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %9 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %10

10:                                               ; preds = %15, %6
  %11 = phi i16 [ %23, %15 ], [ 0, %6 ]
  %12 = phi ptr addrspace(6) [ %18, %15 ], [ %7, %6 ]
  %13 = phi ptr addrspace(6) [ %22, %15 ], [ %2, %6 ]
  %14 = icmp slt i16 %11, 6
  br i1 %14, label %15, label %24

15:                                               ; preds = %10
  %16 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %12, i32 128, i32 14, i32 1)
  %17 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %16, 0
  %18 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %16, 1
  %19 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %17, <256 x i1> %9, i32 0)
  %20 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %19, <64 x float> %19, <256 x i1> %8)
  %21 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %20, <256 x i1> %8)
  %22 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %21, ptr addrspace(6) %13, i32 4, i32 5, i32 1, <256 x i1> undef)
  %23 = add i16 %11, 1
  br label %10

24:                                               ; preds = %10
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %24
  %25 = add i64 %4, 1
  br label %3, !llvm.loop !1

26:                                               ; preds = %3
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
