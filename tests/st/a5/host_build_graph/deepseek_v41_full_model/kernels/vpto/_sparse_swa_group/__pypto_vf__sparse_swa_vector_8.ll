; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float>, <64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vpack.x.v64i32(<64 x i32>, i32)

declare ptr addrspace(6) @llvm.hivm.vsstb.post.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vst()

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__sparse_swa_vector_8(ptr addrspace(6) %0) #0 {
  %2 = getelementptr i32, ptr addrspace(6) %0, i64 17768
  %3 = getelementptr float, ptr addrspace(6) %0, i64 192
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 68560
  %5 = getelementptr float, ptr addrspace(6) %0, i64 8896
  br label %6

6:                                                ; preds = %aivscope.latch, %1
  %7 = phi i64 [ %61, %aivscope.latch ], [ 0, %1 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %62

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %2, i32 0, i32 0, i32 0)
  %12 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %2, i32 256, i32 0, i32 0)
  %13 = getelementptr float, ptr addrspace(6) %3, i64 0
  %14 = getelementptr float, ptr addrspace(6) %3, i64 64
  %15 = getelementptr bfloat, ptr addrspace(6) %4, i64 0
  %16 = getelementptr bfloat, ptr addrspace(6) %4, i64 2048
  %17 = call <256 x i1> @llvm.hivm.pset.b16(i32 8)
  %18 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %10, i32 1)
  %19 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0xC6293E5940000000, <256 x i1> %10, i32 1)
  %20 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %11, <64 x i32> %18, <256 x i1> %10)
  %21 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %12, <64 x i32> %18, <256 x i1> %10)
  br label %22

22:                                               ; preds = %31, %9
  %23 = phi i16 [ %59, %31 ], [ 0, %9 ]
  %24 = phi ptr addrspace(6) [ %34, %31 ], [ %13, %9 ]
  %25 = phi ptr addrspace(6) [ %37, %31 ], [ %14, %9 ]
  %26 = phi ptr addrspace(6) [ %54, %31 ], [ %15, %9 ]
  %27 = phi ptr addrspace(6) [ %56, %31 ], [ %16, %9 ]
  %28 = phi ptr addrspace(6) [ %57, %31 ], [ %5, %9 ]
  %29 = phi ptr addrspace(6) [ %58, %31 ], [ %0, %9 ]
  %30 = icmp slt i16 %23, 32
  br i1 %30, label %31, label %60

31:                                               ; preds = %22
  %32 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %24, i32 512, i32 0, i32 1)
  %33 = extractvalue { <64 x float>, ptr addrspace(6) } %32, 0
  %34 = extractvalue { <64 x float>, ptr addrspace(6) } %32, 1
  %35 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %25, i32 512, i32 0, i32 1)
  %36 = extractvalue { <64 x float>, ptr addrspace(6) } %35, 0
  %37 = extractvalue { <64 x float>, ptr addrspace(6) } %35, 1
  %38 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %33, <64 x float> %19, <256 x i1> %20)
  %39 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %36, <64 x float> %19, <256 x i1> %21)
  %40 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %38, <64 x float> %39, <256 x i1> %10)
  %41 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %40, <256 x i1> %10)
  %42 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %41, <256 x i1> %10, i32 1)
  %43 = call <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float> %38, <64 x float> %42, <256 x i1> %20, i32 1)
  %44 = call <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float> %39, <64 x float> %42, <256 x i1> %21, i32 1)
  %45 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %43, <64 x float> %44, <256 x i1> %10)
  %46 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %43, <256 x i1> %10, i32 0, i32 0, i32 0)
  %47 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %44, <256 x i1> %10, i32 0, i32 0, i32 0)
  %48 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %45, <256 x i1> %10)
  %49 = bitcast <128 x bfloat> %46 to <64 x i32>
  %50 = call <128 x i16> @llvm.hivm.vpack.x.v64i32(<64 x i32> %49, i32 0)
  %51 = bitcast <128 x bfloat> %47 to <64 x i32>
  %52 = call <128 x i16> @llvm.hivm.vpack.x.v64i32(<64 x i32> %51, i32 0)
  %53 = bitcast <128 x i16> %50 to <128 x bfloat>
  %54 = call ptr addrspace(6) @llvm.hivm.vsstb.post.v128bf16(<128 x bfloat> %53, ptr addrspace(6) %26, i32 2097153, i32 1, <256 x i1> %17)
  %55 = bitcast <128 x i16> %52 to <128 x bfloat>
  call void @llvm.hivm.mem.bar.vst.vst()
  %56 = call ptr addrspace(6) @llvm.hivm.vsstb.post.v128bf16(<128 x bfloat> %55, ptr addrspace(6) %27, i32 2097153, i32 1, <256 x i1> %17)
  %57 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %41, ptr addrspace(6) %28, i32 4, i32 5, i32 1, <256 x i1> undef)
  %58 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %48, ptr addrspace(6) %29, i32 4, i32 5, i32 1, <256 x i1> undef)
  %59 = add i16 %23, 1
  br label %22

60:                                               ; preds = %22
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %60
  %61 = add i64 %7, 1
  br label %6, !llvm.loop !1

62:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
